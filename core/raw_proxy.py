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
_CALIBRATE_STRIP_PIXELS = 262_144


def _linear_raw_strip_bytes(sampled_h: int, sampled_w: int) -> int:
    """Estimate chunked ``np.take`` temporary index workspace for uint16 calibration."""
    chunk_rows = max(1, _CALIBRATE_STRIP_PIXELS // max(1, sampled_w * 3))
    return min(sampled_h, chunk_rows) * max(1, sampled_w) * 3 * int(np.dtype(np.intp).itemsize)


_TIFF_READ_BUFFERSIZE = 268_435_456


def _linear_raw_decode_staging_bytes(
    raw_page,
    raw_h: int,
    raw_w: int,
    itemsize: int,
    *,
    needs_byteswap: bool,
) -> int:
    """Estimate transient encoded+decoded strip/tile staging held by ``tifffile.asarray``."""
    raw_comp = getattr(raw_page, "compression", 1)
    compression = int(raw_comp) if raw_comp is not None else 1
    is_contiguous = bool(getattr(raw_page, "is_contiguous", False))
    if compression == 1 and is_contiguous:
        return 0

    offsets = tuple(int(o) for o in (getattr(raw_page, "dataoffsets", None) or ()))
    bytecounts = tuple(int(b) for b in (getattr(raw_page, "databytecounts", None) or ()))
    n_segs = min(len(offsets), len(bytecounts))
    max_seg_bytes = max(
        (max(0, bytecounts[i]) for i in range(n_segs) if offsets[i] > 0 and bytecounts[i] > 0),
        default=0,
    )

    if bool(getattr(raw_page, "is_tiled", False)):
        chunk_h = min(raw_h, int(getattr(raw_page, "tilelength", 0) or raw_h))
        chunk_w = min(raw_w, int(getattr(raw_page, "tilewidth", 0) or raw_w))
    else:
        chunk_h = min(raw_h, int(getattr(raw_page, "rowsperstrip", 0) or raw_h))
        chunk_w = raw_w
    decoded_chunk_bytes = max(0, chunk_h) * max(0, chunk_w) * 3 * itemsize
    bps_raw = getattr(raw_page, "bitspersample", itemsize * 8)
    bps = int(bps_raw) if isinstance(bps_raw, (int, np.integer)) else itemsize * 8
    is_packed = bps != itemsize * 8
    fillorder_raw = getattr(raw_page, "fillorder", 1)
    fillorder_extra = max_seg_bytes if (int(fillorder_raw) if fillorder_raw is not None else 1) == 2 else 0
    pred_raw = getattr(raw_page, "predictor", 1)
    pred_extra = decoded_chunk_bytes if (int(pred_raw) if pred_raw is not None else 1) in (3, 34894, 34895) else 0
    decoded_staging = (
        fillorder_extra
        + (decoded_chunk_bytes if compression != 1 else 0)
        + (decoded_chunk_bytes if is_packed else 0)
        + (decoded_chunk_bytes if needs_byteswap else 0)
        + pred_extra
    )

    if n_segs == 0:
        return decoded_staging
    if n_segs == 1:
        encoded = max(0, bytecounts[0]) if offsets[0] > 0 else 0
        return decoded_staging + encoded

    # TiffPage.asarray calls segments(..., sort=True), which sorts segments by physical
    # file offset before checking adjacency and batching up to _TIFF_READ_BUFFERSIZE.
    segments = sorted(
        ((offsets[i], max(0, bytecounts[i])) for i in range(n_segs)),
        key=lambda seg: seg[0],
    )
    segs_contig = True
    for i in range(n_segs - 1):
        o, b = segments[i]
        no = segments[i + 1][0]
        if o == 0 or b == 0 or no == 0:
            continue
        if o + b != no:
            segs_contig = False
            break

    batches: list[tuple[int, int]] = []
    idx = 0
    while idx < n_segs:
        batch_sum = 0
        last_seg = 0
        while batch_sum <= _TIFF_READ_BUFFERSIZE and idx < n_segs:
            o, b = segments[idx]
            if o > 0 and b > 0:
                batch_sum += b
                last_seg = b
            idx += 1
        batches.append((batch_sum, last_seg))

    if not segs_contig:
        max_decode = max(decoded_staging + batch_sum for batch_sum, _ in batches)
        max_handoff = max(
            (last_seg0 + batch_sum1 for (_, last_seg0), (batch_sum1, _) in zip(batches, batches[1:])),
            default=0,
        )
        return max(max_decode, max_handoff)

    # Contiguous read_segments keeps both `data` and `result` slice list alive during yield,
    # and holds `2 * batch_k + batch_{k+1}` momentarily when reading the next batch.
    max_decode = max((2 * batch_sum + decoded_staging) for batch_sum, _ in batches)
    max_handoff = max(
        ((2 * b0 + b1) for (b0, _), (b1, _) in zip(batches, batches[1:])),
        default=0,
    )
    return max(max_decode, max_handoff)


def _linear_raw_proxy_workspace_bytes(
    raw_h: int,
    raw_w: int,
    pre_h: int,
    pre_w: int,
    *,
    itemsize: int,
    use_memmap: bool,
    needs_calib: bool,
    needs_byteswap: bool,
    is_luma: bool,
    out_dtype: np.dtype,
    orientation: int,
    decode_staging_bytes: int = 0,
) -> int:
    """Return peak live buffer bytes across all sequential LinearRaw proxy phases."""
    stride_y = max(1, raw_h // max(1, pre_h * 2))
    stride_x = max(1, raw_w // max(1, pre_w * 2))
    stride = min(stride_y, stride_x)
    sampled_h = (raw_h + stride - 1) // stride
    sampled_w = (raw_w + stride - 1) // stride
    sampled_bytes = sampled_h * sampled_w * 3 * itemsize
    needs_resize = (sampled_h, sampled_w) != (pre_h, pre_w)
    pre_rgb_bytes = pre_h * pre_w * 3 * itemsize
    strip_bytes = _linear_raw_strip_bytes(sampled_h, sampled_w)

    if use_memmap:
        decode_peak = sampled_bytes
    else:
        full_ifd_bytes = raw_h * raw_w * 3 * itemsize
        decode_peak = max(
            full_ifd_bytes + decode_staging_bytes,
            full_ifd_bytes + (sampled_bytes if stride > 1 else 0),
        )

    # Read-only memmaps at stride==1 that need byteswap or calibration require a copy
    # unless the caller disabled mapping upfront; account for it conservatively here too.
    readonly_stride1 = use_memmap and stride == 1
    swap_peak = sampled_bytes * 2 if (needs_byteswap and readonly_stride1) else 0
    if needs_calib:
        calib_peak = sampled_bytes * 2 if (readonly_stride1 and not needs_byteswap) else sampled_bytes + strip_bytes
    else:
        calib_peak = 0
    resize_peak = (sampled_bytes + pre_rgb_bytes) if needs_resize else 0
    orient_peak = (pre_rgb_bytes * 2) if orientation != 1 else 0
    out_channels = 1 if is_luma else 3
    cvt_out_bytes = pre_h * pre_w * out_channels * itemsize
    cvt_peak = pre_rgb_bytes + cvt_out_bytes
    cast_peak = (
        cvt_out_bytes + pre_h * pre_w * out_channels * int(np.dtype(out_dtype).itemsize)
        if int(np.dtype(out_dtype).itemsize) != itemsize
        else 0
    )
    return max(decode_peak, swap_peak, calib_peak, resize_peak, orient_peak, cvt_peak, cast_peak)


def _linear_raw_proxy_plan(
    source,
    direct_info,
    page_is_memmappable: bool,
    page_dtype: np.dtype,
    target_width: Optional[int],
    *,
    is_luma: bool,
    out_dtype: np.dtype,
    decode_staging_bytes: int = 0,
):
    """Compute unified memmap eligibility and workspace budget for scheduler and decoder."""
    raw_h, raw_w = direct_info.height, direct_info.width
    orientation = direct_info.orientation
    oriented_h, oriented_w = (raw_w, raw_h) if orientation in (5, 6, 7, 8) else (raw_h, raw_w)
    out_h, out_w = _proxy_target_dims(oriented_h, oriented_w, target_width)
    pre_h, pre_w = (out_w, out_h) if orientation in (5, 6, 7, 8) else (out_h, out_w)
    page_dt = np.dtype(page_dtype)
    is_u16 = page_dt.kind == "u" and page_dt.itemsize == 2
    black_val = float(direct_info.black)
    white_val = float(direct_info.white)
    if white_val <= black_val:
        white_val = float(np.iinfo(np.dtype(np.uint16) if is_u16 else page_dt).max)
    gamma_a, gamma_b = (1.0, 0.0) if source.linear_metadata is not None else (2.4, 12.92)
    needs_calib = is_u16 and (black_val > 0.0 or white_val < 65535.0 or gamma_a > 1.0)
    needs_byteswap = not page_dt.newbyteorder(direct_info.byteorder).isnative
    stride_y = max(1, raw_h // max(1, pre_h * 2))
    stride_x = max(1, raw_w // max(1, pre_w * 2))
    stride = min(stride_y, stride_x)
    use_memmap = bool(page_is_memmappable) and (stride > 1 or not (needs_calib or needs_byteswap))
    sampled_h = (raw_h + stride - 1) // stride
    sampled_w = (raw_w + stride - 1) // stride
    itemsize = int(page_dt.itemsize)
    resize_bytes = (
        pre_h * pre_w * 3 * itemsize
        if (sampled_h, sampled_w) != (pre_h, pre_w)
        else 0
    )
    required_bytes = _linear_raw_proxy_workspace_bytes(
        raw_h,
        raw_w,
        pre_h,
        pre_w,
        itemsize=itemsize,
        use_memmap=use_memmap,
        needs_calib=needs_calib,
        needs_byteswap=needs_byteswap,
        is_luma=is_luma,
        out_dtype=out_dtype,
        orientation=orientation,
        decode_staging_bytes=decode_staging_bytes,
    )
    return (
        pre_h,
        pre_w,
        black_val,
        white_val,
        gamma_a,
        gamma_b,
        stride,
        use_memmap,
        needs_calib,
        is_u16,
        resize_bytes,
        required_bytes,
    )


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
    from core.raw_native_demosaic import native_decode_threads

    with native_decode_threads(threads):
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
        # LibRaw is left unlimited here; native demosaics take one thread per worker.
        from core.raw_native_demosaic import native_decode_threads

        with native_decode_threads(1):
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
    black_val: float,
    white_val: float,
    gamma_a: float,
    gamma_b: float,
    exp_shift: float,
    dtype_str: str,
) -> np.ndarray:
    """Build a 65536-entry sensor-to-luma lookup table preserving fractional endpoints."""
    out_dtype = np.dtype(dtype_str)
    max_out = float(np.iinfo(out_dtype).max)
    denom = float(max(1.0, float(white_val) - float(black_val)))
    codes = np.arange(65536, dtype=np.float64)
    if gamma_a <= 1.0 and exp_shift == 1.0:
        return np.minimum(
            np.rint(np.maximum(codes - float(black_val), 0.0) * (max_out / denom)),
            max_out,
        ).astype(out_dtype)
    x = np.clip((codes - float(black_val)) / denom, 0.0, 1.0)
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
            found = _probe_linear_direct_header_from_tif(tif)
            if found is None:
                return None
            direct_info, raw_page = found
            # For sRGB mode (linear_metadata is None), rawpy applies the camera
            # color matrix + WB + gamma. Alignment luma can safely use tifffile
            # directly, whereas RGB exposure proxies defer to rawpy for exact WB/color.
            if not is_luma and source.linear_metadata is None:
                return None

            raw_h, raw_w = direct_info.height, direct_info.width
            if raw_h <= 0 or raw_w <= 0:
                return None
            orientation = direct_info.orientation
            oriented_h, oriented_w = (raw_w, raw_h) if orientation in (5, 6, 7, 8) else (raw_h, raw_w)
            if (oriented_h, oriented_w) != tuple(source.shape[:2]):
                return None

            out_dtype = np.dtype(dtype)
            page_dtype = np.dtype(raw_page.dtype)
            needs_byteswap = not page_dtype.newbyteorder(direct_info.byteorder).isnative
            staging_bytes = _linear_raw_decode_staging_bytes(
                raw_page,
                raw_h,
                raw_w,
                int(page_dtype.itemsize),
                needs_byteswap=needs_byteswap,
            )
            (
                pre_h,
                pre_w,
                black_val,
                white_val,
                gamma_a,
                gamma_b,
                stride,
                use_memmap,
                needs_calib,
                is_u16,
                resize_bytes,
                required_bytes,
            ) = _linear_raw_proxy_plan(
                source,
                direct_info,
                bool(raw_page.is_memmappable),
                page_dtype,
                target_width,
                is_luma=is_luma,
                out_dtype=out_dtype,
                decode_staging_bytes=staging_bytes,
            )
            reserved_readonly_calib = use_memmap and stride == 1
            require_memory(required_bytes)
            if use_memmap:
                mm = raw_page.asarray(out="memmap")
                target_slice_dtype = np.dtype(np.uint16) if (is_u16 and stride > 1) else None
                sampled = np.ascontiguousarray(mm[::stride, ::stride], dtype=target_slice_dtype)
                del mm
            else:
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
    sampled_is_u16 = sampled.dtype.kind == "u" and sampled.dtype.itemsize == 2
    if sampled_is_u16 and sampled.dtype != np.dtype(np.uint16):
        if sampled.flags.writeable:
            sampled.byteswap(inplace=True)
            sampled = sampled.view(np.uint16)
        else:
            from core.resource_policy import require_memory

            require_memory(int(sampled.nbytes) + resize_bytes)
            sampled = np.ascontiguousarray(sampled, dtype=np.uint16)

    # Calibrate & clip in uint16 BEFORE area downscale so alternating shadow/black
    # codes cannot cancel each other during spatial averaging.
    if sampled_is_u16 and needs_calib:
        lut_u16 = _luma_lut(float(black_val), float(white_val), gamma_a, gamma_b, 1.0, np.dtype(np.uint16).str)
        rows, cols = int(sampled.shape[0]), int(sampled.shape[1])
        chunk_rows = max(1, _CALIBRATE_STRIP_PIXELS // max(1, cols * 3))
        if sampled.flags.writeable:
            for r0 in range(0, rows, chunk_rows):
                r1 = min(rows, r0 + chunk_rows)
                np.take(lut_u16, sampled[r0:r1], out=sampled[r0:r1])
        else:
            if not reserved_readonly_calib:
                from core.resource_policy import require_memory

                require_memory(int(sampled.nbytes) + resize_bytes)
            calibrated = np.empty_like(sampled)
            for r0 in range(0, rows, chunk_rows):
                r1 = min(rows, r0 + chunk_rows)
                np.take(lut_u16, sampled[r0:r1], out=calibrated[r0:r1])
            sampled = calibrated
            del calibrated

    if (sampled.shape[0], sampled.shape[1]) != (pre_h, pre_w):
        sampled = cv2.resize(sampled, (pre_w, pre_h), interpolation=cv2.INTER_AREA)

    if orientation != 1:
        sampled = _apply_orientation_value(sampled, orientation)

    if is_luma:
        out = cv2.cvtColor(sampled, cv2.COLOR_RGB2GRAY)
    else:
        out = cv2.cvtColor(sampled, cv2.COLOR_RGB2BGR)
    del sampled

    if out.dtype != out_dtype:
        if out.dtype == np.uint16 and out_dtype == np.uint8:
            out = np.right_shift(out, 8).astype(np.uint8)
        else:
            scale = float(np.iinfo(out_dtype).max) / float(np.iinfo(out.dtype).max)
            out = np.rint(out.astype(np.float32) * scale).astype(out_dtype)
    return out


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


def _bayer_rgb_layout(
    raw,
) -> Optional[tuple[tuple[int, int], tuple[int, int], tuple[int, int], tuple[int, int]]]:
    """Return ``(r_pos, g0_pos, g1_pos, b_pos)`` for a standard 2x2 RGBG Bayer mosaic."""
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
    r_sites: list[tuple[int, int]] = []
    g_sites: list[tuple[int, int]] = []
    b_sites: list[tuple[int, int]] = []
    for r in range(2):
        for c in range(2):
            idx = int(pattern[r, c])
            if not (0 <= idx < len(desc)):
                return None
            ch = desc[idx]
            if ch == "R":
                r_sites.append((r, c))
            elif ch == "G":
                g_sites.append((r, c))
            elif ch == "B":
                b_sites.append((r, c))
            else:
                return None
    if len(r_sites) != 1 or len(g_sites) != 2 or len(b_sites) != 1:
        return None
    return r_sites[0], g_sites[0], g_sites[1], b_sites[0]


def _bayer_wb_multipliers(raw, cfg, *, linear_mode: bool) -> tuple[float, float, float]:
    """Return ``(wb_r, 1.0, wb_b)`` white balance ratios honoring ``cfg``."""
    if linear_mode:
        return (1.0, 1.0, 1.0)
    from core.raw_develop import compute_custom_wb_multipliers

    cam_wb = getattr(raw, "camera_whitebalance", None)
    day_wb = getattr(raw, "daylight_whitebalance", None)
    raw_wb = None
    if cfg.wb_mode == "custom":
        raw_wb = compute_custom_wb_multipliers(cfg.wb_temp_shift, cfg.wb_tint_shift, camera_wb=cam_wb)
    elif cfg.wb_mode == "daylight":
        raw_wb = day_wb if day_wb is not None else cam_wb
    else:
        raw_wb = cam_wb if cam_wb is not None else day_wb
    if raw_wb is None:
        return (1.0, 1.0, 1.0)
    arr = [float(v) for v in raw_wb]
    if len(arr) < 3 or any(not math.isfinite(v) or v <= 0.0 for v in arr[:3]):
        return (1.0, 1.0, 1.0)
    g_wb = arr[1]
    if len(arr) >= 4 and math.isfinite(arr[3]) and arr[3] > 0.0:
        g_wb = 0.5 * (arr[1] + arr[3])
    if g_wb <= 0.0 or not math.isfinite(g_wb):
        return (1.0, 1.0, 1.0)
    return (
        min(max(arr[0] / g_wb, 0.05), 20.0),
        1.0,
        min(max(arr[2] / g_wb, 0.05), 20.0),
    )


def _bayer_green_full_pair(
    vis: np.ndarray,
    lut_g0: np.ndarray,
    lut_g1: np.ndarray,
    green_coords: tuple[tuple[int, int], tuple[int, int]],
) -> np.ndarray:
    """Bilinearly fill Bayer green sites to full resolution without WB zipper."""
    h, w = vis.shape
    out = np.empty((h, w), dtype=lut_g0.dtype)
    (r0, c0), (r1, c1) = green_coords
    g0 = lut_g0[vis[r0::2, c0::2]]
    g1 = lut_g1[vis[r1::2, c1::2]]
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
        out[0::2, 0::2] = ((g0_w + g0_left + g1_w + g1_up + 2) >> 2).astype(lut_g0.dtype)

        g1_right = np.empty_like(g1_w)
        g1_right[:, :-1] = g1_w[:, 1:]
        g1_right[:, -1] = g1_w[:, -1]
        g0_down = np.empty_like(g0_w)
        g0_down[:-1, :] = g0_w[1:, :]
        g0_down[-1, :] = g0_w[-1, :]
        out[1::2, 1::2] = ((g1_w + g1_right + g0_w + g0_down + 2) >> 2).astype(lut_g0.dtype)
    else:  # GRBG / GBRG: non-green sites are (0,1) and (1,0)
        g0_right = np.empty_like(g0_w)
        g0_right[:, :-1] = g0_w[:, 1:]
        g0_right[:, -1] = g0_w[:, -1]
        g1_up = np.empty_like(g1_w)
        g1_up[1:, :] = g1_w[:-1, :]
        g1_up[0, :] = g1_w[0, :]
        out[0::2, 1::2] = ((g0_w + g0_right + g1_w + g1_up + 2) >> 2).astype(lut_g0.dtype)

        g1_left = np.empty_like(g1_w)
        g1_left[:, 1:] = g1_w[:, :-1]
        g1_left[:, 0] = g1_w[:, 0]
        g0_down = np.empty_like(g0_w)
        g0_down[:-1, :] = g0_w[1:, :]
        g0_down[-1, :] = g0_w[-1, :]
        out[1::2, 0::2] = ((g1_w + g1_left + g0_w + g0_down + 2) >> 2).astype(lut_g0.dtype)
    return out


def _bayer_luma_proxy(
    vis: np.ndarray,
    layout: tuple[tuple[int, int], tuple[int, int], tuple[int, int], tuple[int, int]],
    blacks: tuple[float, float, float, float],
    white_val: float,
    wb_rgb: tuple[float, float, float],
    exp_shift: float,
    gamma_a: float,
    gamma_b: float,
    out_dtype: np.dtype,
    *,
    full_res: bool,
    require_memory_fn,
) -> np.ndarray:
    """Compute Rec.601 weighted RGBG Bayer luma proxy at half or full resolution."""
    h, w = vis.shape
    (rr, rc), (g0r, g0c), (g1r, g1c), (br, bc) = layout
    b_r, b_g0, b_g1, b_b = blacks
    wb_r, _, wb_b = wb_rgb

    denom_r = max(1.0, white_val - b_r)
    denom_g0 = max(1.0, white_val - b_g0)
    denom_g1 = max(1.0, white_val - b_g1)
    denom_b = max(1.0, white_val - b_b)

    r_lin = np.clip((vis[rr::2, rc::2].astype(np.float32) - np.float32(b_r)) * np.float32(wb_r * exp_shift / denom_r), 0.0, 1.0)
    g0_lin = np.clip((vis[g0r::2, g0c::2].astype(np.float32) - np.float32(b_g0)) * np.float32(exp_shift / denom_g0), 0.0, 1.0)
    g1_lin = np.clip((vis[g1r::2, g1c::2].astype(np.float32) - np.float32(b_g1)) * np.float32(exp_shift / denom_g1), 0.0, 1.0)
    b_lin = np.clip((vis[br::2, bc::2].astype(np.float32) - np.float32(b_b)) * np.float32(wb_b * exp_shift / denom_b), 0.0, 1.0)

    srgb_lut = _luma_lut(0, 65535, gamma_a, gamma_b, 1.0, out_dtype.str)
    if not full_res:
        luma = (
            np.float32(0.299) * r_lin
            + np.float32(0.587 * 0.5) * (g0_lin + g1_lin)
            + np.float32(0.114) * b_lin
        )
        del r_lin, g0_lin, g1_lin, b_lin
        np.clip(luma, 0.0, 1.0, out=luma)
        codes = np.rint(luma * np.float32(65535.0)).astype(np.uint16)
        del luma
        return srgb_lut[codes]

    g_avg = (g0_lin + g1_lin) * np.float32(0.5)
    del g0_lin, g1_lin
    chroma_half = np.rint(
        (np.float32(0.299) * (r_lin - g_avg) + np.float32(0.114) * (b_lin - g_avg)) * np.float32(65535.0)
    ).astype(np.int16)
    del r_lin, b_lin, g_avg

    require_memory_fn(h * w * (4 + out_dtype.itemsize))
    chroma_full = cv2.resize(chroma_half, (w, h), interpolation=cv2.INTER_LINEAR)
    del chroma_half

    lut_g0 = _luma_lut(float(b_g0), float(white_val), 1.0, 0.0, exp_shift, np.dtype(np.uint16).str)
    lut_g1 = _luma_lut(float(b_g1), float(white_val), 1.0, 0.0, exp_shift, np.dtype(np.uint16).str)
    g_full = _bayer_green_full_pair(vis, lut_g0, lut_g1, ((g0r, g0c), (g1r, g1c)))

    out = np.empty((h, w), dtype=out_dtype)
    for y0 in range(0, h, 512):
        y1 = min(h, y0 + 512)
        lin_blk = g_full[y0:y1].astype(np.int32)
        lin_blk += chroma_full[y0:y1]
        np.clip(lin_blk, 0, 65535, out=lin_blk)
        out[y0:y1] = srgb_lut[lin_blk]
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

            layout = _bayer_rgb_layout(raw)
            can_bayer_luma = (
                layout is not None
                and int(sizes.width) % 2 == 0
                and int(sizes.height) % 2 == 0
                and math.isclose(float(sizes.pixel_aspect), 1.0, abs_tol=1e-6)
                and raw.raw_type == rawpy.RawType.Flat
            )
            if can_bayer_luma:
                assert layout is not None
                vis = np.asarray(raw.raw_image_visible)
                if vis.shape != (int(sizes.height), int(sizes.width)) or vis.dtype != np.uint16:
                    can_bayer_luma = False
                else:
                    black_arr = np.asarray(raw.black_level_per_channel, dtype=np.float64)
                    pat = raw.raw_pattern

                    def _site_black(pos: tuple[int, int]) -> float:
                        ch_idx = int(pat[pos[0], pos[1]])
                        if ch_idx < black_arr.size and math.isfinite(float(black_arr[ch_idx])):
                            return float(black_arr[ch_idx])
                        return 0.0

                    blacks = (
                        _site_black(layout[0]),
                        _site_black(layout[1]),
                        _site_black(layout[2]),
                        _site_black(layout[3]),
                    )
                    white_val = float(raw.white_level)
                    if not math.isfinite(white_val) or white_val <= max(blacks):
                        white_val = 65535.0

                    if source.linear_metadata is not None:
                        gamma_a, gamma_b, exp_shift = 1.0, 0.0, 1.0
                    else:
                        gamma_a, gamma_b = _COLOR_SPACE_GAMMA.get(cfg.output_color, (2.4, 12.92))
                        exp_shift = float(2.0 ** cfg.exposure_ev) if abs(cfg.exposure_ev) > 1e-6 else 1.0

                    wb_rgb = _bayer_wb_multipliers(raw, cfg, linear_mode=(source.linear_metadata is not None))
                    pre_h, pre_w = (out_w, out_h) if orientation in (5, 6, 7, 8) else (out_h, out_w)
                    full_res = pre_w > (int(sizes.width) // 2)
                    green = _bayer_luma_proxy(
                        vis,
                        layout,
                        blacks,
                        white_val,
                        wb_rgb,
                        exp_shift,
                        gamma_a,
                        gamma_b,
                        out_dtype,
                        full_res=full_res,
                        require_memory_fn=require_memory,
                    )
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


def _root_raw_source(frame: Any):
    from core.source_frames import PreparedFrame, ProcessedFrame, RetainedFrame, SourceFrame

    current = frame
    while isinstance(current, ProcessedFrame):
        if isinstance(current, (PreparedFrame, RetainedFrame)):
            return None
        current = current.source
    return current if type(current) is SourceFrame else None


def _probe_linear_direct_header_from_tif(tif):
    from utils.linear_dng import _extract_direct_linear_info, _read_linear_dng_header_from_tif

    pages = list(tif.pages)
    sub_pages = list(pages[0].pages) if pages and pages[0].pages else []
    all_pages = pages + sub_pages
    direct_info = None
    if tif.is_dng:
        _, direct_info = _read_linear_dng_header_from_tif(tif)
    else:
        candidates = [p for p in all_pages if int(getattr(p, "photometric", -1)) == _LINEAR_RAW_PHOTOMETRIC]
        if candidates and pages:
            direct_info = _extract_direct_linear_info(tif, pages[0], candidates[0])
    if direct_info is None or direct_info.samplesperpixel != 3:
        return None
    raw_page = next((p for p in all_pages if int(p.offset) == direct_info.page_offset), None)
    if raw_page is None:
        return None
    return direct_info, raw_page


def _probe_linear_direct_header(path: str):
    details = _probe_linear_proxy_details(path)
    return details[0] if details is not None else None


def _probe_linear_proxy_details(path: str):
    ext = os.path.splitext(path)[1].lower()
    if ext not in (".dng", ".tif", ".tiff"):
        return None
    import tifffile

    try:
        with tifffile.TiffFile(path) as tif:
            found = _probe_linear_direct_header_from_tif(tif)
            if found is None:
                return None
            direct_info, raw_page = found
            page_dtype = np.dtype(raw_page.dtype)
            needs_byteswap = not page_dtype.newbyteorder(direct_info.byteorder).isnative
            staging_bytes = _linear_raw_decode_staging_bytes(
                raw_page,
                direct_info.height,
                direct_info.width,
                int(page_dtype.itemsize),
                needs_byteswap=needs_byteswap,
            )
            return direct_info, bool(raw_page.is_memmappable), page_dtype, staging_bytes
    except (tifffile.TiffFileError, OSError, ValueError, KeyError, AttributeError, TypeError) as exc:
        logger.debug("LinearRaw header probe fell back for %s: %s", path, exc, exc_info=True)
        return None


def estimate_raw_proxy_decode_bytes(
    frame: Any,
    target_width: Optional[int],
    *,
    is_luma: bool = True,
) -> int:
    """Estimate header-only transient RAW/TIFF decoder workspace for a proxy decode."""
    from core.resource_policy import raw_decode_bytes
    from core.source_frames import frame_resolution_bytes

    source = unwrap_raw_proxy_source(frame) or _root_raw_source(frame)
    if source is None:
        return frame_resolution_bytes(frame, metadata_only=True)

    oriented_h, oriented_w = int(source.shape[0]), int(source.shape[1])
    out_h, out_w = _proxy_target_dims(oriented_h, oriented_w, target_width)

    details = _probe_linear_proxy_details(source.path)
    if details is not None and (is_luma or source.linear_metadata is not None):
        direct_info, page_is_memmappable, page_dtype, staging_bytes = details
        raw_h, raw_w = direct_info.height, direct_info.width
        expected_shape = (raw_w, raw_h) if direct_info.orientation in (5, 6, 7, 8) else (raw_h, raw_w)
        if raw_h > 0 and raw_w > 0 and expected_shape == tuple(source.shape[:2]):
            plan = _linear_raw_proxy_plan(
                source,
                direct_info,
                page_is_memmappable,
                page_dtype,
                target_width,
                is_luma=is_luma,
                out_dtype=np.dtype(getattr(source, "dtype", np.uint16)),
                decode_staging_bytes=staging_bytes,
            )
            return int(plan[-1])

    try:
        file_bytes = os.path.getsize(source.path)
    except OSError:
        file_bytes = 0

    sensor_shape: tuple[int, ...] = tuple(getattr(source, "raw_sensor_shape", ()) or ())
    if len(sensor_shape) >= 2:
        sensor_h, sensor_w = int(sensor_shape[0]), int(sensor_shape[1])
        cfa = True
    else:
        sensor_h, sensor_w = oriented_h, oriented_w
        cfa = False
    raw_out = oriented_h * oriented_w * 6 if out_w > (oriented_w // 2) else out_h * out_w * 6
    return raw_decode_bytes(sensor_w, sensor_h, raw_out, file_bytes, cfa=cfa)


def estimate_raw_full_decode_bytes(frame: Any) -> int:
    """Estimate header-only transient RAW/TIFF decoder workspace for full decode."""
    from core.resource_policy import raw_decode_bytes
    from core.source_frames import frame_resolution_bytes

    source = _root_raw_source(frame)
    if source is None:
        return frame_resolution_bytes(frame, metadata_only=True)

    h, w = int(source.shape[0]), int(source.shape[1])
    out_bytes = frame_resolution_bytes(source, metadata_only=True)
    try:
        file_bytes = os.path.getsize(source.path)
    except OSError:
        file_bytes = 0

    direct_info = _probe_linear_direct_header(source.path)
    if direct_info is not None and source.linear_metadata is not None:
        if direct_info.is_memmappable:
            return raw_decode_bytes(w, h, out_bytes, file_bytes, linear_direct=True)
        # Compressed LinearRaw materializes the full uncompressed IFD plus output.
        full_ifd_bytes = direct_info.width * direct_info.height * max(1, direct_info.samplesperpixel) * 2
        return full_ifd_bytes + out_bytes + file_bytes

    sensor_shape: tuple[int, ...] = tuple(getattr(source, "raw_sensor_shape", ()) or ())
    if len(sensor_shape) >= 2:
        return raw_decode_bytes(int(sensor_shape[0]), int(sensor_shape[1]), out_bytes, file_bytes, cfa=True)
    return raw_decode_bytes(w, h, out_bytes, file_bytes, cfa=False)
