"""Pure helpers for the live preview engine (no PyQt6, no session state).

Migrated from ``core/live_preview.py`` and ``dialogs/live_preview.py`` so the
two large modules stay inside their line budgets, plus the large-stack proxy
edge model and the decode-budget admission helpers.
"""
from __future__ import annotations

from collections import OrderedDict
from collections.abc import Callable, Iterable, Sequence
from contextlib import contextmanager
import math
import os
from typing import Any, Optional

import cv2
import numpy as np

__all__ = [
    "PREVIEW_SIZES", "LIVE_PREVIEW_CLASSIC_METHODS", "ADAPTIVE_PROXY_MIN_EDGE", "ADAPTIVE_STACK_THRESHOLD",
    "NormalizedTransforms", "resolve_target_edge", "translation_3x3", "as_matrix_3x3", "transform_to_3x3",
    "normalize_cached_transforms", "scale_matrix", "valid_crop_from_matrices", "normalize_hist_counts",
    "chunk_ranges", "lru_get", "lru_put", "uniform_depth_histogram", "adaptive_proxy_edge",
    "decode_lane_workers", "estimate_decode_slot_bytes", "reserve_decode_slot", "call_with_fallback",
    "jpeg_dct_plan", "decode_jpeg_reduced", "prepare_slot_cost", "weber_laplacian_response",
    "approx_array_bytes",
    "default_preview_cache_bytes",
    "session_proxy_size", "session_get_source_frame", "session_render", "unpack_render_result",
]

PREVIEW_SIZES: dict[str, int] = {"small": 480, "medium": 720, "large": 1024}
LIVE_PREVIEW_CLASSIC_METHODS: tuple[str, ...] = ("guided_filter", "gfgfgf", "dct", "dtcwt")
ADAPTIVE_STACK_THRESHOLD = 30
ADAPTIVE_PROXY_MIN_EDGE = 256


class NormalizedTransforms:
    """Normalized per-frame 3x3 matrices plus source/destination geometry."""

    __slots__ = ("matrices", "src_shape", "dst_size", "pre_cropped", "exposure_gains")

    def __init__(self, matrices: tuple[np.ndarray, ...], src_shape: tuple[int, int],
                 dst_size: tuple[int, int] | None = None, pre_cropped: bool = False,
                 exposure_gains: tuple[Any, ...] | None = None) -> None:
        self.matrices = tuple(matrices)
        self.src_shape = src_shape
        self.dst_size = dst_size
        self.pre_cropped = pre_cropped
        self.exposure_gains = exposure_gains


def _check_cancel(cancel_check: Callable[[], bool] | None) -> None:
    from core.live_preview import LivePreviewCancelled
    if cancel_check is not None and cancel_check():
        raise LivePreviewCancelled("Live preview operation cancelled")


def resolve_target_edge(size: str | int) -> tuple[str, int]:
    if isinstance(size, str):
        key = size.lower().strip()
        if key not in PREVIEW_SIZES:
            raise ValueError(f"Unknown preview size {size!r}; expected one of {tuple(PREVIEW_SIZES)}")
        return key, PREVIEW_SIZES[key]
    if isinstance(size, (int, np.integer)) and not isinstance(size, bool):
        edge = int(size)
        if not (32 <= edge <= 4096):
            raise ValueError(f"Preview size edge must be in [32, 4096], got {edge}")
        return f"{edge}px", edge
    raise ValueError(f"Invalid preview size specification: {size!r}")


def translation_3x3(dx: float, dy: float) -> np.ndarray:
    return np.array([[1.0, 0.0, float(dx)], [0.0, 1.0, float(dy)], [0.0, 0.0, 1.0]], dtype=np.float64)


def as_matrix_3x3(mat: Any) -> np.ndarray:
    arr = np.asarray(mat, dtype=np.float64)
    if arr.shape == (9,):
        arr = arr.reshape(3, 3)
    elif arr.shape == (2, 3):
        out = np.eye(3, dtype=np.float64)
        out[:2, :] = arr
        return out
    if arr.shape != (3, 3) or not np.all(np.isfinite(arr)):
        raise ValueError(f"Expected finite 3x3 or 2x3 transform matrix, got shape {arr.shape}")
    return arr.copy()


def transform_to_3x3(tr: Any) -> np.ndarray:
    from core.openfocus_alignment import TranslationTransform
    return translation_3x3(tr.dx, tr.dy) if isinstance(tr, TranslationTransform) else np.linalg.inv(np.asarray(tr.inverse_matrix, dtype=np.float64))


def normalize_cached_transforms(cached_transforms: Any, count: int, fallback_src_shape: tuple[int, int]) -> NormalizedTransforms | None:
    from core.live_preview import extract_cached_transforms
    if cached_transforms is None:
        return None
    if isinstance(cached_transforms, NormalizedTransforms):
        return cached_transforms if len(cached_transforms.matrices) == count else None
    from core.openfocus_alignment import AlignmentPlan, TranslationPlan
    from core.registration import PerspectiveAlignmentPlan, PerspectiveStage
    if isinstance(cached_transforms, (PerspectiveAlignmentPlan, PerspectiveStage)):
        stages = cached_transforms.stages if isinstance(cached_transforms, PerspectiveAlignmentPlan) else (cached_transforms,)
        if not stages or len(stages[0].sources) != count:
            return None
        src_shape = (int(stages[0].sources[0].shape[0]), int(stages[0].sources[0].shape[1]))
        dst_size = (int(stages[-1].dsize[0]), int(stages[-1].dsize[1]))
        matrices = []
        for idx in range(count):
            total = np.eye(3, dtype=np.float64)
            for stage in stages:
                total = np.asarray(stage.matrices[idx], dtype=np.float64).reshape(3, 3) @ total
            matrices.append(total)
        return NormalizedTransforms(tuple(matrices), src_shape, dst_size, pre_cropped=True)
    if isinstance(cached_transforms, (AlignmentPlan, TranslationPlan)):
        if len(cached_transforms.transforms) != count:
            return None
        src_shape = (int(cached_transforms.reference.shape[0]), int(cached_transforms.reference.shape[1]))
        return NormalizedTransforms(tuple(transform_to_3x3(t) for t in cached_transforms.transforms), src_shape)
    extracted = extract_cached_transforms(cached_transforms)
    if isinstance(extracted, NormalizedTransforms) and len(extracted.matrices) == count:
        return extracted
    src_shape, raw_list = fallback_src_shape, cached_transforms
    if isinstance(cached_transforms, dict) and "matrices" in cached_transforms:
        raw_list = cached_transforms["matrices"]
        if (sh := cached_transforms.get("source_shape")) is not None:
            src_shape = (int(sh[0]), int(sh[1]))
    return NormalizedTransforms(tuple(as_matrix_3x3(m) for m in raw_list), src_shape) if isinstance(raw_list, Sequence) and len(raw_list) == count else None


def scale_matrix(matrix: np.ndarray, src_from: tuple[int, int], src_to: tuple[int, int],
                 dst_from: tuple[int, int] | None = None, dst_to: tuple[int, int] | None = None) -> np.ndarray:
    h_sf, w_sf = src_from
    h_st, w_st = src_to
    h_df, w_df = src_from if dst_from is None else dst_from
    h_dt, w_dt = src_to if dst_to is None else dst_to
    return (np.diag([w_dt / max(float(w_df), 1.0), h_dt / max(float(h_df), 1.0), 1.0])
            @ matrix @ np.diag([w_sf / max(float(w_st), 1.0), h_sf / max(float(h_st), 1.0), 1.0]))


def valid_crop_from_matrices(matrices: Sequence[np.ndarray], shape_hw: tuple[int, int], margin: int = 1) -> tuple[int, int, int, int]:
    h, w = shape_hw
    corners = np.array([[0.0, float(w), float(w), 0.0], [0.0, 0.0, float(h), float(h)], [1.0, 1.0, 1.0, 1.0]], dtype=np.float64)
    top, bottom, left, right = 0.0, float(h), 0.0, float(w)
    for mat in matrices:
        t = mat @ corners
        denom = t[2:3, :]
        if not np.all(np.isfinite(t)) or np.any(np.abs(denom) < 1e-8):
            continue
        xs, ys = t[0] / denom[0], t[1] / denom[0]
        top, bottom = max(top, float(max(ys[0], ys[1]))), min(bottom, float(min(ys[2], ys[3])))
        left, right = max(left, float(max(xs[0], xs[3]))), min(right, float(min(xs[1], xs[2])))
    t_i, b_i = max(0, int(math.ceil(top)) + (margin if top > 0 else 0)), min(h, int(math.floor(bottom)) - (margin if bottom < h else 0))
    l_i, r_i = max(0, int(math.ceil(left)) + (margin if left > 0 else 0)), min(w, int(math.floor(right)) - (margin if right < w else 0))
    return (0, h, 0, w) if (b_i - t_i < max(16, h // 3) or r_i - l_i < max(16, w // 3)) else (t_i, b_i, l_i, r_i)


def normalize_hist_counts(counts: np.ndarray, n_total: int, start: int, end: int) -> np.ndarray:
    hist = np.zeros(n_total, dtype=np.float32)
    if (total := float(counts.sum())) > 0.0:
        hist[start : end + 1] = counts.astype(np.float32, copy=False) / np.float32(total)
    return hist


def chunk_ranges(total: int, chunks: int) -> list[tuple[int, int]]:
    chunks = max(1, min(chunks, total))
    step = (total + chunks - 1) // chunks
    return [(i, min(total, i + step)) for i in range(0, total, step)]


def lru_get(cache: OrderedDict, key: Any) -> Any:
    if (val := cache.get(key)) is not None:
        cache.move_to_end(key)
    return val


def lru_put(cache: OrderedDict, key: Any, val: Any, max_entries: int) -> Any:
    cache[key] = val
    while len(cache) > max_entries:
        cache.popitem(last=False)
    return val


def uniform_depth_histogram(frame_count: int, start: int, end: int) -> np.ndarray:
    hist = np.zeros(frame_count, dtype=np.float32)
    span = max(1, end - start + 1)
    hist[start : end + 1] = 1.0 / span
    return hist


def adaptive_proxy_edge(frame_count: int, requested_edge: int, max_cache_bytes: int,
                        available_budget: int, src_pixels: int | None = None, *,
                        src_shape: Sequence[int] | None = None) -> int:
    """Proxy long edge fitting the stack in budget; ``src_shape`` (h, w) supplies the aspect ratio.

    ``src_pixels`` stays accepted for call compatibility; the aspect estimate comes from
    ``src_shape`` when given, else the 0.67 default typical of camera sensors.
    """
    if frame_count < ADAPTIVE_STACK_THRESHOLD:
        return requested_edge
    budget = max(1, min(int(max_cache_bytes), int(available_budget)))
    per_px = 3 * frame_count + min(4 * frame_count, 256) + 8
    floor = min(ADAPTIVE_PROXY_MIN_EDGE, requested_edge)
    if src_shape is not None:
        short_edge, long_edge = sorted((int(src_shape[0]), int(src_shape[1])))
        aspect = short_edge / long_edge if long_edge > 0 and short_edge > 0 else 0.67
    else:
        aspect = 0.67
    edge_limit = int(math.sqrt(budget / per_px / max(aspect, 1e-9)))
    return max(floor, min(requested_edge, edge_limit))


def decode_lane_workers(frame_count: int, slot_cost: int, available_budget: int, max_workers: int) -> int:
    if slot_cost <= 0:
        return max(1, min(int(max_workers), max(1, frame_count)))
    return max(1, min(int(max_workers), int(available_budget) // int(slot_cost)))


def estimate_decode_slot_bytes(frame: Any) -> int:
    from core.source_frames import frame_resolution_bytes
    return max(0, int(frame_resolution_bytes(frame, metadata_only=True)))


_JPEG_FAST_EXTENSIONS = ('.jpg', '.jpeg')
_JPEG_DCT_STEPS = ((8.0, 8), (4.0, 4), (2.0, 2))


def jpeg_dct_plan(source: Any, target_edge: int) -> tuple[str, int, int] | None:
    """(path, orientation, divisor) when a page-0 JPEG can decode straight at libjpeg DCT scale."""
    from core.source_frames import SourceFrame
    if not isinstance(source, SourceFrame) or getattr(source, 'page', 0) != 0:
        return None
    if getattr(source, 'linear_metadata', None) is not None or float(getattr(source, 'scale', 1.0)) != 1.0:
        return None
    path = os.fspath(source.path)
    if os.path.splitext(path)[1].lower() not in _JPEG_FAST_EXTENSIONS:
        return None
    ratio = max(int(source.shape[0]), int(source.shape[1])) / float(max(1, int(target_edge)))
    divisor = next((step for threshold, step in _JPEG_DCT_STEPS if ratio >= threshold), 0)
    return None if not divisor else (path, int(getattr(source, 'orientation', 1) or 1), divisor)


def decode_jpeg_reduced(source: Any, target_edge: int) -> np.ndarray | None:
    """Unicode-safe JPEG decode at DCT scale (GIL-free); None when the standard path must run."""
    if (plan := jpeg_dct_plan(source, target_edge)) is None:
        return None
    path, orientation, divisor = plan
    try:
        decoded = cv2.imdecode(np.fromfile(path, dtype=np.uint8), getattr(cv2, f'IMREAD_REDUCED_COLOR_{divisor}'))
    except OSError:
        return None
    if decoded is None:
        return None
    if orientation != 1:
        from core.image_loader import _apply_orientation_value
        decoded = _apply_orientation_value(decoded, orientation)
    return np.ascontiguousarray(decoded)


def prepare_slot_cost(item: Any, target_edge: int) -> int:
    """Decode admission cost per IO lane: reduced-DCT JPEGs cost compressed file bytes plus decode/resize scratch."""
    if (plan := jpeg_dct_plan(item, target_edge)) is not None:
        h, w = max(1, int(item.shape[0]) // plan[2]), max(1, int(item.shape[1]) // plan[2])
        try:
            compressed = os.path.getsize(plan[0])
        except OSError:
            compressed = 0
        return compressed + 2 * h * w * 3
    return estimate_decode_slot_bytes(item)


def _native_weber_response():
    try:
        from core._native import load_native
        mod = load_native()
        return None if mod is None else getattr(mod, "of_lp_weber_response", None)
    except (ImportError, OSError, RuntimeError, AttributeError, ValueError, TypeError):
        return None


def weber_laplacian_response(gray: np.ndarray, expected: np.ndarray) -> np.ndarray:
    """Weber-normalized Laplacian detail |g - exp| / (max(g, exp) + 12), stored as uint8 x255."""
    if (type(gray) is np.ndarray and type(expected) is np.ndarray
            and gray.ndim == 2 and expected.ndim == 2 and gray.shape == expected.shape
            and gray.size and gray.dtype == expected.dtype and gray.dtype.isnative
            and gray.dtype in (np.uint8, np.uint16)
            and (native := _native_weber_response()) is not None):
        out = np.empty(gray.shape, dtype=np.uint8)
        try:
            native(gray, expected, out)
            return out
        except (ImportError, OSError, RuntimeError, AttributeError, ValueError, TypeError):
            pass
    g, e = gray.astype(np.float32), expected.astype(np.float32)
    return np.clip(np.rint(np.abs(g - e) / (np.maximum(g, e) + np.float32(12.0)) * np.float32(255.0)),
                   0.0, 255.0).astype(np.uint8)


def default_preview_cache_bytes(frame_ram_budget_bytes: int, floor_bytes: int = 155 * 1024 * 1024) -> int:
    """Default proxy cache size: half the frame RAM budget, clamped to [floor, 768 MiB]."""
    return min(768 * 1024 * 1024, max(int(floor_bytes), int(frame_ram_budget_bytes) // 2))


@contextmanager
def reserve_decode_slot(resident: int, slot: int):
    from core.resource_policy import reserve_decode_bytes
    with reserve_decode_bytes(max(0, int(resident) + int(slot))):
        yield


def call_with_fallback(fn, args: tuple, kwargs_candidates: Sequence[dict[str, Any]]):
    for idx, kw in enumerate(kwargs_candidates):
        try:
            return fn(*args, **kw)
        except TypeError:
            if idx == len(kwargs_candidates) - 1:
                raise
    return None


def session_proxy_size(session) -> tuple[int, int]:
    for attr in ("proxy_size", "frame_size", "resolution"):
        val = val() if callable(val := getattr(session, attr, None)) else val
        if isinstance(val, (tuple, list)) and len(val) == 2:
            return int(val[0]), int(val[1])
    if (frame := session_get_source_frame(session, 0, aligned=True)) is not None and hasattr(frame, "shape"):
        return int(frame.shape[1]), int(frame.shape[0])
    return (0, 0)


def session_get_source_frame(session, index: int, *, aligned: bool = True) -> Optional[np.ndarray]:
    if callable(getter := getattr(session, "get_source_frame", None)):
        try:
            return getter(index, aligned=aligned)
        except TypeError:
            return getter(index) if aligned else None
    frames = getattr(session, "aligned_frames", None) or getattr(session, "frames", None)
    return frames[index] if (frames is not None and 0 <= index < len(frames)) else None


def session_render(session, *, method: str, params: dict, substack_range, draft: bool = False,
                   sensor_denoise: bool = False, use_gpu: bool = True, base_frame: str = "none",
                   sort_mode: str = "asc", exposure_match: bool = True, should_cancel=None):
    if not callable(render_fn := getattr(session, "render", None)):
        raise RuntimeError("LivePreviewSession has no render() method")
    try:
        from core.live_preview import LivePreviewRequest
        core_kw = {"method": method, "substack_range": substack_range, "draft": bool(draft),
                   "parameters": dict(params), "sensor_denoise": bool(sensor_denoise)}
        full_kw = {**core_kw, "use_gpu": bool(use_gpu), "base_frame": str(base_frame),
                   "sort_mode": str(sort_mode), "exposure_match": bool(exposure_match)}
        req = call_with_fallback(LivePreviewRequest, (), (full_kw, core_kw))
        return call_with_fallback(render_fn, (req,), ({"cancel_check": should_cancel}, {"should_cancel": should_cancel}, {}))
    except (ImportError, TypeError):
        pass
    legacy = {"method": method, "radius": int(params.get("radius", 8)), "smoothing": float(params.get("smoothing", 4.0)),
              "feather": int(params.get("feather", 3)), "substack_range": substack_range}
    return call_with_fallback(
        render_fn, (),
        ({"method": method, "parameters": dict(params), "substack_range": substack_range, "draft": bool(draft)},
         {**legacy, "draft": bool(draft)}, legacy),
    )


def unpack_render_result(result, fallback_ms: float, *, fallback_draft: bool = False) -> tuple[Optional[np.ndarray], Optional[np.ndarray], float, bool]:
    if isinstance(result, np.ndarray):
        return result, None, fallback_ms, bool(fallback_draft)
    image = next((v for attr in ("image_bgr", "image", "fused") if (v := getattr(result, attr, None)) is not None), None)
    elapsed = getattr(result, "elapsed_ms", None)
    return image, getattr(result, "depth_histogram", None), float(elapsed) if elapsed is not None else fallback_ms, bool(getattr(result, "is_draft", fallback_draft))


def approx_array_bytes(arrays: Iterable[Any]) -> int:
    """Sum distinct NumPy array byte footprints across an iterable of arrays/None."""
    seen, total = set(), 0
    for arr in arrays:
        if isinstance(arr, np.ndarray) and id(arr) not in seen:
            seen.add(id(arr))
            total += int(arr.nbytes)
    return total
