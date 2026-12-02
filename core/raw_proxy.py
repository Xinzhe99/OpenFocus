"""Proxy-resolution RAW decoding for alignment, depth estimation, and exposure gains.

Unwraps unmodified RAW ``SourceFrame`` descriptors (and explicit pass-through
wrappers) to produce downscaled luminance or BGR proxies without running a full
AHD demosaic. Non-RAW frames or frames modified by sensor cleanup or spatial
transforms return ``None`` so callers fall back to ``resolve_frame``.
"""
from __future__ import annotations

from contextlib import contextmanager, nullcontext
from functools import lru_cache, partial
import math
import os
from typing import Any, Iterator, Optional, Sequence

import cv2
import numpy as np

from utils.logging_setup import get_logger

logger = get_logger(__name__)

_LINEAR_RAW_PHOTOMETRIC = 34892
_RAW_FLIP_TO_EXIF = (1, 2, 4, 3, 5, 8, 6, 7)


def _check_cancel(should_cancel) -> None:
    if should_cancel is not None and should_cancel():
        from core.registration import RegistrationCancelled

        raise RegistrationCancelled()


@contextmanager
def rawpy_openmp_threads(threads: Optional[int] = None) -> Iterator[None]:
    """Ensure LibRaw/rawpy OpenMP is not pinned to 1 thread under bounded pools."""
    if threads is None:
        cpu = os.cpu_count() or 1
        threads = max(2, min(4, cpu // 2 if cpu > 2 else cpu))
    threads = max(1, int(threads))
    if threads < 2:
        yield
        return
    try:
        from threadpoolctl import ThreadpoolController

        controller = ThreadpoolController().select(user_api="openmp")
    except Exception:
        yield
        return
    with controller.limit(limits=threads):
        yield


@contextmanager
def raw_decode_openmp_scope(active_workers: int = 1) -> Iterator[None]:
    """Allow bounded LibRaw/OpenMP threads per worker during a single RAW decode."""
    cpus = max(1, os.cpu_count() or 1)
    workers = max(1, int(active_workers))
    threads = max(1, min(12, cpus // workers))
    if threads < 2:
        yield
        return
    with rawpy_openmp_threads(threads):
        yield


def _is_passthrough_processor(frame: Any) -> bool:
    from core.source_frames import _ExposureGain

    processor = getattr(frame, "processor", None)
    return (
        isinstance(processor, _ExposureGain)
        and processor.gain == 1.0
        and not processor.normalize
    )


def unwrap_raw_proxy_source(frame: Any):
    """Return the underlying RAW ``SourceFrame`` if pixels are unaltered, else ``None``.

    Rejects materialized frames (``RetainedFrame`` / ``PreparedFrame``) and any
    pixel-mutating, cropping, or warping processor so alignment proxies never
    bypass sensor defect repair, denoise, or prior registration stages.
    """
    from core.image_loader import is_raw_source
    from core.source_frames import PreparedFrame, ProcessedFrame, RetainedFrame, SourceFrame

    current = frame
    while isinstance(current, ProcessedFrame):
        if isinstance(current, (PreparedFrame, RetainedFrame)):
            return None
        if not _is_passthrough_processor(current):
            return None
        current = current.source

    if type(current) is not SourceFrame:
        return None
    if (
        current.transforms
        or current.scale != 1.0
        or not current.path
        or not current.fingerprint
        or current._rgb_tiff_offset is not None
    ):
        return None
    if len(current.shape) != 3 or current.shape[2] != 3:
        return None
    if np.dtype(current.dtype) not in (np.dtype(np.uint8), np.dtype(np.uint16)):
        return None
    if not (current.raw_sensor_shape or current.linear_metadata is not None or is_raw_source(current.path)):
        return None
    return current


def is_raw_proxy_candidate(frame: Any) -> bool:
    """Return True when ``frame`` can be decoded via a RAW proxy."""
    return unwrap_raw_proxy_source(frame) is not None


def unwrap_raw_geometry_chain(frame: Any) -> Optional[tuple[Any, tuple[Any, ...]]]:
    """Unwrap spatial warp/crop/exposure wrappers down to an unaltered RAW ``SourceFrame``.

    Returns ``(source_frame, outer_to_inner_ops_reversed)`` where operations are
    ordered from innermost (applied directly to ``source_frame``) to outermost,
    or ``None`` if any unknown or pixel-mutating processor is encountered.
    """
    from core import openfocus_alignment as _oa
    from core.registration import PerspectiveWarp
    from core.source_frames import (
        PreparedFrame,
        ProcessedFrame,
        RetainedFrame,
        _ExposureGain,
        _crop_pixels,
    )

    ops: list[Any] = []
    current = frame
    while isinstance(current, ProcessedFrame):
        if isinstance(current, (PreparedFrame, RetainedFrame)):
            return None
        proc = current.processor
        if isinstance(proc, _ExposureGain):
            if not (proc.gain == 1.0 and not proc.normalize):
                ops.append(("exposure", proc, current.shape))
        elif isinstance(proc, PerspectiveWarp):
            ops.append(("perspective", proc, current.shape))
        elif isinstance(proc, partial) and proc.func is _crop_pixels:
            ops.append(("crop", proc.keywords, current.shape))
        elif isinstance(proc, partial) and proc.func in (
            _oa._ORIGINAL_APPLY_ALIGNMENT,
            _oa.apply_alignment,
        ):
            ops.append(("openfocus_align", proc.keywords, current.shape))
        elif isinstance(proc, partial) and proc.func in (
            _oa._ORIGINAL_APPLY_TRANSLATION,
            _oa.apply_translation,
        ):
            ops.append(("openfocus_translate", proc.keywords, current.shape))
        else:
            return None
        current = current.source

    source = unwrap_raw_proxy_source(current)
    if source is None:
        return None
    ops.reverse()
    return source, tuple(ops)


def apply_proxy_geometry_ops(
    proxy: np.ndarray,
    source_shape: tuple[int, ...],
    ops: Sequence[tuple[str, Any, tuple[int, ...]]],
    *,
    should_cancel=None,
) -> Optional[np.ndarray]:
    """Apply scaled spatial warps/crops to a downscaled proxy image.

    Returns ``None`` if an operation cannot be represented cleanly at proxy scale
    (e.g. an unmeasured ``_ExposureGain`` with ``gain is None``).
    """
    if not ops:
        return proxy
    from core import openfocus_alignment as _oa

    cur = proxy
    cur_full_h, cur_full_w = int(source_shape[0]), int(source_shape[1])
    for kind, payload, out_shape in ops:
        _check_cancel(should_cancel)
        sx = cur.shape[1] / float(max(1, cur_full_w))
        sy = cur.shape[0] / float(max(1, cur_full_h))
        if kind == "crop":
            rx = int(payload["x"])
            ry = int(payload["y"])
            rw = int(payload["width"])
            rh = int(payload["height"])
            channels = payload.get("channels")
            px0 = max(0, min(cur.shape[1] - 1, int(round(rx * sx))))
            py0 = max(0, min(cur.shape[0] - 1, int(round(ry * sy))))
            pw = max(1, int(round(rw * sx)))
            ph = max(1, int(round(rh * sy)))
            px1 = min(cur.shape[1], px0 + pw)
            py1 = min(cur.shape[0], py0 + ph)
            cur = cur[py0:py1, px0:px1]
            if channels is not None and cur.ndim == 3:
                cur = cur[:, :, :channels]
            cur_full_h, cur_full_w = int(out_shape[0]), int(out_shape[1])
        elif kind == "perspective":
            dst_full_w, dst_full_h = int(payload.dsize[0]), int(payload.dsize[1])
            pw = max(1, int(round(dst_full_w * sx)))
            ph = max(1, int(round(dst_full_h * sy)))
            M = np.asarray(payload.matrix, dtype=np.float64).reshape(3, 3)
            S_out = np.diag([sx, sy, 1.0])
            S_in_inv = np.diag([1.0 / sx, 1.0 / sy, 1.0])
            M_proxy = S_out @ M @ S_in_inv
            cur = cv2.warpPerspective(
                cur,
                M_proxy,
                (pw, ph),
                flags=cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_CONSTANT,
            )
            cur_full_h, cur_full_w = dst_full_h, dst_full_w
        elif kind == "openfocus_align":
            transform = payload["transform"]
            f8 = transform.f8
            f8_proxy = (
                float(f8[0]) * sx,
                float(f8[1]) * sy,
                float(f8[2]) * sx,
                float(f8[3]) * sy,
                float(f8[4]),
                float(f8[5]),
                float(f8[6]),
                float(f8[7]),
            )
            cur = _oa._warp_alignment(cur, f8_proxy, should_cancel)
            cur_full_h, cur_full_w = int(out_shape[0]), int(out_shape[1])
        elif kind == "openfocus_translate":
            transform = payload["transform"]
            dx_p = float(transform.dx) * sx
            dy_p = float(transform.dy) * sy
            M_proxy = np.array([[1.0, 0.0, dx_p], [0.0, 1.0, dy_p]], dtype=np.float32)
            cur = cv2.warpAffine(
                cur,
                M_proxy,
                (cur.shape[1], cur.shape[0]),
                flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                borderMode=cv2.BORDER_CONSTANT,
            )
            cur_full_h, cur_full_w = int(out_shape[0]), int(out_shape[1])
        elif kind == "exposure":
            if payload.gain is None:
                return None
            if payload.normalize and cur.dtype != np.float32:
                scale = np.float32(255.0 / 65535.0) if cur.dtype == np.uint16 else np.float32(1.0)
                cur = cur.astype(np.float32) * scale
            if payload.gain != 1.0:
                from utils.image_utils import apply_exposure_gain

                cur = apply_exposure_gain(cur, payload.gain)
            cur_full_h, cur_full_w = int(out_shape[0]), int(out_shape[1])
        else:
            return None
    return cur


@lru_cache(maxsize=64)
def _luma_lut(
    black_int: int,
    white_int: int,
    gamma_a: float,
    gamma_b: float,
    exp_shift: float,
    dtype_str: str,
) -> np.ndarray:
    """Build a 65536-entry sensor-to-luma lookup table for Bayer green samples."""
    out_dtype = np.dtype(dtype_str)
    max_out = float(np.iinfo(out_dtype).max)
    denom = float(max(1, white_int - black_int))
    codes = np.arange(65536, dtype=np.float64)
    x = np.clip((codes - float(black_int)) / denom, 0.0, 1.0)
    if exp_shift != 1.0:
        x = np.clip(x * exp_shift, 0.0, 1.0)
    if gamma_a > 1.0:
        if gamma_b > 0.0:
            # Standard sRGB / Rec.709 transfer curve (LibRaw gamma=(2.4, 12.92)).
            threshold = 0.04045 / gamma_b
            y = np.where(
                x <= threshold,
                x * gamma_b,
                1.055 * np.power(np.maximum(x, threshold), 1.0 / gamma_a) - 0.055,
            )
        else:
            y = np.power(x, 1.0 / gamma_a)
        x = np.clip(y, 0.0, 1.0)
    return np.rint(x * max_out).clip(0.0, max_out).astype(out_dtype)


def _proxy_target_dims(
    src_h: int,
    src_w: int,
    target_width: Optional[int],
) -> tuple[int, int]:
    if target_width is None or target_width <= 0 or src_w <= target_width:
        return src_h, src_w
    scale = float(target_width) / float(src_w)
    return max(1, int(round(src_h * scale))), max(1, int(round(src_w * scale)))


def _read_linear_raw_tiff_proxy(
    source,
    target_width: Optional[int],
    *,
    is_luma: bool,
    dtype: np.dtype,
    should_cancel,
) -> Optional[np.ndarray]:
    """Fast direct ``tifffile`` reader for ``LinearRaw`` DNGs (photometric=34892)."""
    ext = os.path.splitext(source.path)[1].lower()
    if ext not in (".dng", ".tif", ".tiff"):
        return None
    import tifffile
    from core.image_loader import _apply_orientation_value
    from core.resource_policy import require_memory

    _check_cancel(should_cancel)
    try:
        with tifffile.TiffFile(source.path) as tif:
            pages = list(tif.pages)
            if pages and pages[0].pages:
                pages = pages + list(pages[0].pages)
            raw_page = None
            for p in pages:
                if int(getattr(p, "photometric", -1)) == _LINEAR_RAW_PHOTOMETRIC and int(p.samplesperpixel) == 3:
                    raw_page = p
                    break
            if raw_page is None:
                return None
            # Only intercept LinearRaw RGB IFDs; let CFA DNGs go through LibRaw.
            if (
                raw_page.is_tiled
                or int(raw_page.planarconfig) != 1
                or raw_page.dtype not in (np.uint8, np.uint16)
            ):
                return None
            # For sRGB mode (linear_metadata is None), rawpy applies the camera
            # color matrix + WB + gamma. Alignment luma can safely use tifffile
            # directly, whereas RGB exposure proxies defer to rawpy for exact WB/color.
            if not is_luma and source.linear_metadata is None:
                return None

            raw_h, raw_w = int(raw_page.imagelength), int(raw_page.imagewidth)
            if raw_h <= 0 or raw_w <= 0:
                return None
            ori_tag = raw_page.tags.get("Orientation") or tif.pages[0].tags.get("Orientation")
            orientation = int(ori_tag.value) if ori_tag is not None else 1
            if orientation not in range(1, 9):
                orientation = 1

            oriented_h, oriented_w = (raw_w, raw_h) if orientation in (5, 6, 7, 8) else (raw_h, raw_w)
            if (oriented_h, oriented_w) != tuple(source.shape[:2]):
                return None

            out_h, out_w = _proxy_target_dims(oriented_h, oriented_w, target_width)
            pre_h, pre_w = (out_w, out_h) if orientation in (5, 6, 7, 8) else (out_h, out_w)

            # Read BlackLevel (50714) and WhiteLevel (50717) tags if present.
            black_val = 0.0
            white_val = float(np.iinfo(raw_page.dtype).max)
            black_tag = raw_page.tags.get(50714) or tif.pages[0].tags.get(50714)
            if black_tag is not None:
                b_arr = np.asarray(black_tag.value, dtype=np.float64).ravel()
                if b_arr.size:
                    black_val = float(np.mean(b_arr))
            white_tag = raw_page.tags.get(50717) or tif.pages[0].tags.get(50717)
            if white_tag is not None:
                w_arr = np.asarray(white_tag.value, dtype=np.float64).ravel()
                if w_arr.size:
                    white_val = float(np.min(w_arr))
            if white_val <= black_val:
                white_val = float(np.iinfo(raw_page.dtype).max)

            stride_y = max(1, raw_h // max(1, pre_h * 2))
            stride_x = max(1, raw_w // max(1, pre_w * 2))
            stride = min(stride_y, stride_x)
            if raw_page.is_memmappable:
                est_bytes = ((raw_h + stride - 1) // stride) * ((raw_w + stride - 1) // stride) * 3 * raw_page.dtype.itemsize * 2
                require_memory(est_bytes)
                mm = raw_page.asarray(out="memmap")
                sampled = np.ascontiguousarray(mm[::stride, ::stride])
                del mm
            else:
                require_memory(raw_h * raw_w * 3 * raw_page.dtype.itemsize * 2)
                full = raw_page.asarray(maxworkers=1)
                sampled = np.ascontiguousarray(full[::stride, ::stride])
                del full
    except Exception as exc:
        from core.registration import RegistrationCancelled
        from core.resource_policy import ResourceLimitError

        if isinstance(exc, (RegistrationCancelled, ResourceLimitError)):
            raise
        if should_cancel is not None and should_cancel():
            raise RegistrationCancelled() from exc
        return None

    _check_cancel(should_cancel)
    if (sampled.shape[0], sampled.shape[1]) != (pre_h, pre_w):
        sampled = cv2.resize(sampled, (pre_w, pre_h), interpolation=cv2.INTER_AREA)

    if orientation != 1:
        sampled = _apply_orientation_value(sampled, orientation)

    out_dtype = np.dtype(dtype)
    # Apply black/white normalization (+ sRGB gamma if linear_metadata is None).
    if sampled.dtype == np.uint16:
        gamma_a, gamma_b = (1.0, 0.0) if source.linear_metadata is not None else (2.4, 12.92)
        if black_val > 0.0 or white_val < 65535.0 or gamma_a > 1.0 or out_dtype != np.uint16:
            lut = _luma_lut(int(round(black_val)), int(round(white_val)), gamma_a, gamma_b, 1.0, out_dtype.str)
            sampled = lut[sampled]
    elif out_dtype != sampled.dtype:
        scale = float(np.iinfo(out_dtype).max) / float(np.iinfo(sampled.dtype).max)
        sampled = np.rint(sampled.astype(np.float32) * scale).astype(out_dtype)

    if is_luma:
        gray = cv2.cvtColor(sampled, cv2.COLOR_RGB2GRAY)
        return gray
    return cv2.cvtColor(sampled, cv2.COLOR_RGB2BGR)


def _raw_oriented_shape(sizes) -> tuple[int, int, int]:
    width, height = int(sizes.width), int(sizes.height)
    aspect = float(sizes.pixel_aspect)
    if aspect < 1:
        height = round(height / aspect)
    elif aspect > 1:
        width = round(width * aspect)
    flip = int(getattr(sizes, "flip", 0))
    orientation = _RAW_FLIP_TO_EXIF[flip] if 0 <= flip < len(_RAW_FLIP_TO_EXIF) else 1
    if orientation in (5, 6, 7, 8):
        width, height = height, width
    return height, width, orientation


def _bayer_green_coords(raw) -> Optional[tuple[tuple[int, int], ...]]:
    try:
        if raw.raw_type != raw.raw_type.Flat or int(raw.num_colors) != 3:
            return None
    except (AttributeError, TypeError, ValueError) as exc:
        logger.debug("Bayer CFA check failed: %s", exc)
        return None
    pattern = getattr(raw, "raw_pattern", None)
    if pattern is None or np.shape(pattern) != (2, 2):
        return None
    desc_raw = getattr(raw, "color_desc", b"")
    if isinstance(desc_raw, bytes):
        desc = desc_raw.decode("ascii", errors="ignore")
    else:
        desc = str(desc_raw)
    green_ids = {idx for idx, ch in enumerate(desc) if ch == "G"}
    if not green_ids:
        return None
    coords = tuple(
        (r, c)
        for r in range(2)
        for c in range(2)
        if int(pattern[r, c]) in green_ids
    )
    return coords if coords else None


def _bayer_green_full(
    vis: np.ndarray,
    lut: np.ndarray,
    green_coords: tuple[tuple[int, int], ...],
) -> np.ndarray:
    """Bilinearly fill pure Bayer green sites to full resolution without WB zipper."""
    h, w = vis.shape
    if len(green_coords) != 2:
        r0, c0 = green_coords[0]
        half_g = lut[vis[r0::2, c0::2]]
        return cv2.resize(half_g, (w, h), interpolation=cv2.INTER_LINEAR)

    out = np.empty((h, w), dtype=lut.dtype)
    (r0, c0), (r1, c1) = green_coords
    g0 = lut[vis[r0::2, c0::2]]
    g1 = lut[vis[r1::2, c1::2]]
    out[r0::2, c0::2] = g0
    out[r1::2, c1::2] = g1
    g0_w = g0.astype(np.uint32)
    g1_w = g1.astype(np.uint32)

    if r0 == 0 and c0 == 1:  # RGGB / BGGR: non-green sites are (0,0) and (1,1)
        g0_left = np.empty_like(g0_w)
        g0_left[:, 1:] = g0_w[:, :-1]
        g0_left[:, 0] = g0_w[:, 0]
        g1_up = np.empty_like(g1_w)
        g1_up[1:, :] = g1_w[:-1, :]
        g1_up[0, :] = g1_w[0, :]
        out[0::2, 0::2] = ((g0_w + g0_left + g1_w + g1_up + 2) >> 2).astype(lut.dtype)

        g1_right = np.empty_like(g1_w)
        g1_right[:, :-1] = g1_w[:, 1:]
        g1_right[:, -1] = g1_w[:, -1]
        g0_down = np.empty_like(g0_w)
        g0_down[:-1, :] = g0_w[1:, :]
        g0_down[-1, :] = g0_w[-1, :]
        out[1::2, 1::2] = ((g1_w + g1_right + g0_w + g0_down + 2) >> 2).astype(lut.dtype)
    else:  # GRBG / GBRG: non-green sites are (0,1) and (1,0)
        g0_right = np.empty_like(g0_w)
        g0_right[:, :-1] = g0_w[:, 1:]
        g0_right[:, -1] = g0_w[:, -1]
        g1_up = np.empty_like(g1_w)
        g1_up[1:, :] = g1_w[:-1, :]
        g1_up[0, :] = g1_w[0, :]
        out[0::2, 1::2] = ((g0_w + g0_right + g1_w + g1_up + 2) >> 2).astype(lut.dtype)

        g1_left = np.empty_like(g1_w)
        g1_left[:, 1:] = g1_w[:, :-1]
        g1_left[:, 0] = g1_w[:, 0]
        g0_down = np.empty_like(g0_w)
        g0_down[:-1, :] = g0_w[1:, :]
        g0_down[-1, :] = g0_w[-1, :]
        out[1::2, 0::2] = ((g1_w + g1_left + g0_w + g0_down + 2) >> 2).astype(lut.dtype)
    return out


def decode_raw_luma_proxy(
    frame: Any,
    target_width: Optional[int],
    *,
    dtype: Any = np.uint8,
    should_cancel=None,
) -> Optional[np.ndarray]:
    """Decode a downscaled luminance proxy directly from an unaltered RAW ``SourceFrame``.

    Returns a 2D ``np.ndarray`` (uint8 or uint16) oriented to match
    ``frame.shape[:2]``, or ``None`` if ``frame`` is not an eligible RAW source.
    """
    source = unwrap_raw_proxy_source(frame)
    if source is None:
        return None

    _check_cancel(should_cancel)
    source.validate_source()
    out_dtype = np.dtype(dtype)
    if out_dtype not in (np.dtype(np.uint8), np.dtype(np.uint16)):
        raise ValueError(f"Unsupported proxy luma dtype: {out_dtype}")

    linear_proxy = _read_linear_raw_tiff_proxy(
        source, target_width, is_luma=True, dtype=out_dtype, should_cancel=should_cancel,
    )
    if linear_proxy is not None:
        return linear_proxy

    from core.image_loader import RAWPY_AVAILABLE, _apply_orientation_value

    if not RAWPY_AVAILABLE:
        return None
    import rawpy
    from core.raw_develop import (
        _COLOR_SPACE_GAMMA,
        build_linear_rawpy_postprocess_kwargs,
        build_rawpy_postprocess_kwargs,
        load_raw_develop_settings,
        open_raw_with_dng_fallback,
    )
    from core.resource_policy import raw_decode_bytes, raw_sensor_shape, require_memory

    cfg = load_raw_develop_settings()
    try:
        with open_raw_with_dng_fallback(source.path, cfg, rawpy_module=rawpy) as (raw, opened_path):
            _check_cancel(should_cancel)
            sizes = raw.sizes
            oriented_h, oriented_w, orientation = _raw_oriented_shape(sizes)
            if (oriented_h, oriented_w) != tuple(source.shape[:2]):
                return None
            out_h, out_w = _proxy_target_dims(oriented_h, oriented_w, target_width)
            sensor_h, sensor_w = raw_sensor_shape(sizes)

            # NOTE: In rawpy/LibRaw, accessing raw.raw_type or raw.raw_pattern
            # implicitly triggers unpack(); admit RAM using header-only sizes
            # and unpack explicitly before inspecting mosaic layout.
            file_bytes = os.path.getsize(opened_path)
            est_out = ((oriented_h + 1) // 2) * ((oriented_w + 1) // 2) * 6
            require_memory(raw_decode_bytes(sensor_w, sensor_h, est_out, file_bytes))
            _check_cancel(should_cancel)
            raw.unpack()
            _check_cancel(should_cancel)

            green_coords = _bayer_green_coords(raw)
            can_bayer_green = (
                green_coords is not None
                and int(sizes.width) % 2 == 0
                and int(sizes.height) % 2 == 0
                and math.isclose(float(sizes.pixel_aspect), 1.0, abs_tol=1e-6)
                and raw.raw_type == rawpy.RawType.Flat
            )
            if can_bayer_green:
                assert green_coords is not None
                vis = np.asarray(raw.raw_image_visible)
                if vis.shape != (int(sizes.height), int(sizes.width)) or vis.dtype != np.uint16:
                    can_bayer_green = False
                else:
                    black_arr = np.asarray(raw.black_level_per_channel, dtype=np.float64)
                    pat = raw.raw_pattern
                    g_blacks = [
                        float(black_arr[int(pat[r, c])])
                        for r, c in green_coords
                        if int(pat[r, c]) < black_arr.size
                    ]
                    black_val = float(np.mean(g_blacks)) if g_blacks else 0.0
                    white_val = float(raw.white_level)
                    if not math.isfinite(white_val) or white_val <= black_val:
                        white_val = 65535.0

                    if source.linear_metadata is not None:
                        gamma_a, gamma_b, exp_shift = 1.0, 0.0, 1.0
                    else:
                        gamma_a, gamma_b = _COLOR_SPACE_GAMMA.get(cfg.output_color, (2.4, 12.92))
                        exp_shift = float(2.0 ** cfg.exposure_ev) if abs(cfg.exposure_ev) > 1e-6 else 1.0

                    lut = _luma_lut(
                        int(round(black_val)),
                        int(round(white_val)),
                        gamma_a,
                        gamma_b,
                        exp_shift,
                        out_dtype.str,
                    )
                    pre_h, pre_w = (out_w, out_h) if orientation in (5, 6, 7, 8) else (out_h, out_w)
                    # When >half resolution is requested (e.g. OpenFocus fine alignment),
                    # interpolate pure green CFA sites to full resolution without WB zipper.
                    if pre_w > (int(sizes.width) // 2):
                        require_memory(sensor_h * sensor_w * 2 + int(sizes.height) * int(sizes.width) * out_dtype.itemsize * 2)
                        green = _bayer_green_full(vis, lut, green_coords)
                    else:
                        if len(green_coords) == 2:
                            (r0, c0), (r1, c1) = green_coords
                            g1 = vis[r0::2, c0::2]
                            g2 = vis[r1::2, c1::2]
                            # Overflow-safe integer average centered on the 2x2 Bayer cell.
                            green = (g1 >> 1) + (g2 >> 1) + ((g1 & g2) & 1)
                        else:
                            r0, c0 = green_coords[0]
                            green = np.ascontiguousarray(vis[r0::2, c0::2])
                        # Applying the LUT before downscaling preserves gamma-domain
                        # area averaging and halves resize bytes when out_dtype is uint8.
                        green = lut[green]
                    if (green.shape[0], green.shape[1]) != (pre_h, pre_w):
                        green = cv2.resize(green, (pre_w, pre_h), interpolation=cv2.INTER_AREA)
                    if orientation != 1:
                        green = _apply_orientation_value(green, orientation)
                    _check_cancel(should_cancel)
                    return green

            # Non-Bayer (e.g. X-Trans) or odd-dimension / non-square-pixel fallback:
            # use LibRaw half_size=True with LINEAR demosaic when supported.
            is_cfa_mosaic = raw.raw_type == rawpy.RawType.Flat
            half_ok = (
                is_cfa_mosaic
                and int(sizes.width) % 2 == 0
                and int(sizes.height) % 2 == 0
                and np.shape(raw.raw_pattern) == (2, 2)
                and int(raw.num_colors) == 3
            )
            half_scale = half_ok or (is_cfa_mosaic and np.shape(raw.raw_pattern) == (6, 6))
            if not half_scale:
                require_memory(raw_decode_bytes(sensor_w, sensor_h, oriented_h * oriented_w * 6, file_bytes))
            _check_cancel(should_cancel)
            bps = 8 if (out_dtype == np.uint8 and source.linear_metadata is None) else 16
            if source.linear_metadata is not None:
                post_kwargs = build_linear_rawpy_postprocess_kwargs(
                    None if cfg.is_default() else cfg,
                    half_size=half_scale,
                    rawpy_module=rawpy,
                )
            else:
                cam_wb = getattr(raw, "camera_whitebalance", None) if cfg.wb_mode == "custom" else None
                post_kwargs = build_rawpy_postprocess_kwargs(
                    cfg, bps=bps, half_size=half_scale, camera_wb=cam_wb, rawpy_module=rawpy,
                )
            linear_enum = getattr(getattr(rawpy, "DemosaicAlgorithm", None), "LINEAR", None)
            if linear_enum is not None and getattr(linear_enum, "isSupported", True):
                post_kwargs["demosaic_algorithm"] = linear_enum
            with rawpy_openmp_threads():
                rgb = raw.postprocess(**post_kwargs)
            white_scale = 1.0
            if source.linear_metadata is not None:
                black_arr = np.asarray(raw.black_level_per_channel, dtype=np.float64)
                white_net = float(raw.white_level) - float(black_arr.min())
                if math.isfinite(white_net) and 0 < white_net < 65535.0:
                    white_scale = 65535.0 / white_net
    except Exception as exc:
        from core.registration import RegistrationCancelled
        from core.resource_policy import ResourceLimitError

        if isinstance(exc, (RegistrationCancelled, ResourceLimitError)):
            raise
        if should_cancel is not None and should_cancel():
            raise RegistrationCancelled() from exc
        return None

    _check_cancel(should_cancel)
    if white_scale != 1.0:
        rgb = np.minimum(np.rint(rgb.astype(np.float32) * white_scale), 65535.0).astype(np.uint16)
    if (rgb.shape[0], rgb.shape[1]) != (out_h, out_w) and not (half_scale and target_width is None):
        rgb = cv2.resize(rgb, (out_w, out_h), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY) if rgb.ndim == 3 else rgb
    if gray.dtype != out_dtype:
        if gray.dtype == np.uint16 and out_dtype == np.uint8:
            gray = np.right_shift(gray, 8).astype(np.uint8)
        else:
            gray = (gray.astype(np.uint16) << 8)
    _check_cancel(should_cancel)
    return gray


def decode_raw_rgb_proxy(
    frame: Any,
    target_width: Optional[int],
    *,
    dtype: Any = None,
    should_cancel=None,
) -> Optional[np.ndarray]:
    """Decode a downscaled BGR proxy directly from an unaltered RAW ``SourceFrame``.

    Uses ``tifffile`` direct reads for ``LinearRaw`` DNGs (when ``linear_metadata``
    is active) and ``rawpy.postprocess(half_size=True, ...)`` with active WB,
    color matrix, and gamma for CFA RAWs so global RGB statistics match full decode.
    """
    source = unwrap_raw_proxy_source(frame)
    if source is None:
        return None

    _check_cancel(should_cancel)
    source.validate_source()
    out_dtype = np.dtype(source.dtype if dtype is None else dtype)
    if out_dtype not in (np.dtype(np.uint8), np.dtype(np.uint16)):
        raise ValueError(f"Unsupported proxy RGB dtype: {out_dtype}")

    linear_proxy = _read_linear_raw_tiff_proxy(
        source, target_width, is_luma=False, dtype=out_dtype, should_cancel=should_cancel,
    )
    if linear_proxy is not None:
        return linear_proxy

    from core.image_loader import RAWPY_AVAILABLE, _exchange_red_blue, rgb_to_bgr

    if not RAWPY_AVAILABLE:
        return None
    import rawpy
    from core.raw_develop import (
        build_linear_rawpy_postprocess_kwargs,
        build_rawpy_postprocess_kwargs,
        load_raw_develop_settings,
        open_raw_with_dng_fallback,
    )
    from core.resource_policy import raw_decode_bytes, raw_sensor_shape, require_memory

    cfg = load_raw_develop_settings()
    try:
        with open_raw_with_dng_fallback(source.path, cfg, rawpy_module=rawpy) as (raw, opened_path):
            _check_cancel(should_cancel)
            sizes = raw.sizes
            oriented_h, oriented_w, _ = _raw_oriented_shape(sizes)
            if (oriented_h, oriented_w) != tuple(source.shape[:2]):
                return None
            out_h, out_w = _proxy_target_dims(oriented_h, oriented_w, target_width)
            sensor_h, sensor_w = raw_sensor_shape(sizes)

            # Avoid inspecting raw_type/raw_pattern before raw.unpack() (rawpy auto-unpacks).
            file_bytes = os.path.getsize(opened_path)
            est_out = ((oriented_h + 1) // 2) * ((oriented_w + 1) // 2) * 6
            require_memory(raw_decode_bytes(sensor_w, sensor_h, est_out, file_bytes))
            _check_cancel(should_cancel)
            raw.unpack()
            _check_cancel(should_cancel)

            is_cfa = raw.raw_type == rawpy.RawType.Flat
            half_ok = (
                is_cfa
                and int(raw.num_colors) == 3
                and np.shape(raw.raw_pattern) in ((2, 2), (6, 6))
                and int(sizes.width) % 2 == 0
                and int(sizes.height) % 2 == 0
            )
            if not half_ok:
                require_memory(raw_decode_bytes(sensor_w, sensor_h, oriented_h * oriented_w * 6, file_bytes))
            _check_cancel(should_cancel)
            bps = 8 if (out_dtype == np.uint8 and source.linear_metadata is None) else 16
            if source.linear_metadata is not None:
                post_kwargs = build_linear_rawpy_postprocess_kwargs(
                    None if cfg.is_default() else cfg,
                    half_size=half_ok,
                    rawpy_module=rawpy,
                )
            else:
                cam_wb = getattr(raw, "camera_whitebalance", None) if cfg.wb_mode == "custom" else None
                post_kwargs = build_rawpy_postprocess_kwargs(
                    cfg, bps=bps, half_size=half_ok, camera_wb=cam_wb, rawpy_module=rawpy,
                )
            with rawpy_openmp_threads():
                rgb = raw.postprocess(**post_kwargs)
            white_scale = 1.0
            if source.linear_metadata is not None:
                black_arr = np.asarray(raw.black_level_per_channel, dtype=np.float64)
                white_net = float(raw.white_level) - float(black_arr.min())
                if math.isfinite(white_net) and 0 < white_net < 65535.0:
                    white_scale = 65535.0 / white_net
    except Exception as exc:
        from core.registration import RegistrationCancelled
        from core.resource_policy import ResourceLimitError

        if isinstance(exc, (RegistrationCancelled, ResourceLimitError)):
            raise
        if should_cancel is not None and should_cancel():
            raise RegistrationCancelled() from exc
        return None

    _check_cancel(should_cancel)
    if white_scale != 1.0:
        lut = _luma_lut(0, int(round(65535.0 / white_scale)), 1.0, 0.0, 1.0, out_dtype.str)
        rgb = lut[rgb]
    if (rgb.shape[0], rgb.shape[1]) != (out_h, out_w):
        rgb = cv2.resize(rgb, (out_w, out_h), interpolation=cv2.INTER_AREA)
    if rgb.dtype != out_dtype:
        if rgb.dtype == np.uint16 and out_dtype == np.uint8:
            rgb = np.right_shift(rgb, 8).astype(np.uint8)
        else:
            rgb = rgb.astype(np.uint16) << 8
    if (
        rgb.ndim == 3
        and rgb.shape[2] == 3
        and rgb.dtype in (np.uint8, np.uint16)
        and rgb.flags.c_contiguous
        and rgb.flags.writeable
    ):
        _exchange_red_blue(rgb)
        return rgb
    return rgb_to_bgr(rgb)
