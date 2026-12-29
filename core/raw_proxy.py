"""Proxy-resolution RAW decoding for alignment, depth estimation, and exposure gains."""
from __future__ import annotations

from contextlib import contextmanager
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
_TIFF_READ_BUFFERSIZE = 268_435_456


def _linear_raw_strip_bytes(sampled_h: int, sampled_w: int) -> int:
    chunk_rows = max(1, _CALIBRATE_STRIP_PIXELS // max(1, sampled_w * 3))
    return min(sampled_h, chunk_rows) * max(1, sampled_w) * 3 * int(np.dtype(np.intp).itemsize)


def _page_int(raw_page, attr: str, default: int) -> int:
    val = getattr(raw_page, attr, default)
    return int(val) if val is not None else default


def _safe_file_size(path: str) -> int:
    try:
        return os.path.getsize(path)
    except OSError:
        return 0


def _linear_raw_decode_staging_bytes(
    raw_page, raw_h: int, raw_w: int, itemsize: int, *, needs_byteswap: bool,
) -> int:
    """Estimate transient encoded+decoded strip/tile staging held by ``tifffile.asarray``."""
    compression = _page_int(raw_page, "compression", 1)
    if compression == 1 and bool(getattr(raw_page, "is_contiguous", False)):
        return 0
    offsets = tuple(int(o) for o in (getattr(raw_page, "dataoffsets", None) or ()))
    bytecounts = tuple(int(b) for b in (getattr(raw_page, "databytecounts", None) or ()))
    n_segs = min(len(offsets), len(bytecounts))
    max_seg_bytes = max((max(0, bytecounts[i]) for i in range(n_segs)
                         if offsets[i] > 0 and bytecounts[i] > 0), default=0)
    if bool(getattr(raw_page, "is_tiled", False)):
        chunk_h = min(raw_h, int(getattr(raw_page, "tilelength", 0) or raw_h))
        chunk_w = min(raw_w, int(getattr(raw_page, "tilewidth", 0) or raw_w))
    else:
        chunk_h, chunk_w = min(raw_h, int(getattr(raw_page, "rowsperstrip", 0) or raw_h)), raw_w
    decoded_chunk = max(0, chunk_h) * max(0, chunk_w) * 3 * itemsize
    bps_raw = getattr(raw_page, "bitspersample", itemsize * 8)
    bps = int(bps_raw) if isinstance(bps_raw, (int, np.integer)) else itemsize * 8
    decoded_staging = (
        (max_seg_bytes if _page_int(raw_page, "fillorder", 1) == 2 else 0)
        + (decoded_chunk if compression != 1 else 0)
        + (decoded_chunk if bps != itemsize * 8 else 0)
        + (decoded_chunk if needs_byteswap else 0)
        + (decoded_chunk if _page_int(raw_page, "predictor", 1) in (3, 34894, 34895) else 0)
    )
    if n_segs == 0:
        return decoded_staging
    if n_segs == 1:
        return decoded_staging + (max(0, bytecounts[0]) if offsets[0] > 0 else 0)
    segments = sorted(((offsets[i], max(0, bytecounts[i])) for i in range(n_segs)), key=lambda s: s[0])
    segs_contig = all(
        o == 0 or b == 0 or segments[i + 1][0] == 0 or o + b == segments[i + 1][0]
        for i, (o, b) in enumerate(segments[:-1])
    )
    batches: list[tuple[int, int]] = []
    idx = 0
    while idx < n_segs:
        batch_sum = last_seg = 0
        while batch_sum <= _TIFF_READ_BUFFERSIZE and idx < n_segs:
            o, b = segments[idx]
            if o > 0 and b > 0:
                batch_sum += b
                last_seg = b
            idx += 1
        batches.append((batch_sum, last_seg))
    if not segs_contig:
        max_decode = max(decoded_staging + bs for bs, _ in batches)
        max_handoff = max((ls0 + bs1 for (_, ls0), (bs1, _) in zip(batches, batches[1:])), default=0)
        return max(max_decode, max_handoff)
    max_decode = max(2 * bs + decoded_staging for bs, _ in batches)
    max_handoff = max((2 * b0 + b1 for (b0, _), (b1, _) in zip(batches, batches[1:])), default=0)
    return max(max_decode, max_handoff)


def _linear_raw_proxy_workspace_bytes(
    raw_h: int, raw_w: int, pre_h: int, pre_w: int, *,
    itemsize: int, use_memmap: bool, needs_calib: bool, needs_byteswap: bool,
    is_luma: bool, out_dtype: np.dtype, orientation: int, decode_staging_bytes: int = 0,
) -> int:
    """Return peak live buffer bytes across all sequential LinearRaw proxy phases."""
    stride = min(max(1, raw_h // max(1, pre_h * 2)), max(1, raw_w // max(1, pre_w * 2)))
    sampled_h, sampled_w = (raw_h + stride - 1) // stride, (raw_w + stride - 1) // stride
    sampled_bytes = sampled_h * sampled_w * 3 * itemsize
    pre_rgb_bytes = pre_h * pre_w * 3 * itemsize
    strip_bytes = _linear_raw_strip_bytes(sampled_h, sampled_w)
    if use_memmap:
        decode_peak = sampled_bytes
    else:
        full_ifd_bytes = raw_h * raw_w * 3 * itemsize
        decode_peak = max(full_ifd_bytes + decode_staging_bytes,
                          full_ifd_bytes + (sampled_bytes if stride > 1 else 0))
    readonly_stride1 = use_memmap and stride == 1
    swap_peak = sampled_bytes * 2 if (needs_byteswap and readonly_stride1) else 0
    calib_peak = (0 if not needs_calib else
                  sampled_bytes * 2 if (readonly_stride1 and not needs_byteswap)
                  else sampled_bytes + strip_bytes)
    resize_peak = (sampled_bytes + pre_rgb_bytes) if (sampled_h, sampled_w) != (pre_h, pre_w) else 0
    orient_peak = (pre_rgb_bytes * 2) if orientation != 1 else 0
    out_channels = 1 if is_luma else 3
    cvt_out_bytes = pre_h * pre_w * out_channels * itemsize
    cvt_peak = pre_rgb_bytes + cvt_out_bytes
    out_itemsize = int(np.dtype(out_dtype).itemsize)
    cast_peak = cvt_out_bytes + pre_h * pre_w * out_channels * out_itemsize if out_itemsize != itemsize else 0
    return max(decode_peak, swap_peak, calib_peak, resize_peak, orient_peak, cvt_peak, cast_peak)


def _linear_raw_proxy_plan(
    source, direct_info, page_is_memmappable: bool, page_dtype: np.dtype,
    target_width: Optional[int], *, is_luma: bool, out_dtype: np.dtype, decode_staging_bytes: int = 0,
):
    raw_h, raw_w, orientation = direct_info.height, direct_info.width, direct_info.orientation
    oriented_h, oriented_w = (raw_w, raw_h) if orientation in (5, 6, 7, 8) else (raw_h, raw_w)
    out_h, out_w = _proxy_target_dims(oriented_h, oriented_w, target_width)
    pre_h, pre_w = (out_w, out_h) if orientation in (5, 6, 7, 8) else (out_h, out_w)
    page_dt = np.dtype(page_dtype)
    is_u16 = page_dt.kind == "u" and page_dt.itemsize == 2
    black_val, white_val = float(direct_info.black), float(direct_info.white)
    if white_val <= black_val:
        white_val = float(np.iinfo(np.dtype(np.uint16) if is_u16 else page_dt).max)
    gamma_a, gamma_b = (1.0, 0.0) if source.linear_metadata is not None else (2.4, 12.92)
    needs_calib = is_u16 and (black_val > 0.0 or white_val < 65535.0 or gamma_a > 1.0)
    needs_byteswap = not page_dt.newbyteorder(direct_info.byteorder).isnative
    stride = min(max(1, raw_h // max(1, pre_h * 2)), max(1, raw_w // max(1, pre_w * 2)))
    use_memmap = bool(page_is_memmappable) and (stride > 1 or not (needs_calib or needs_byteswap))
    sampled_h, sampled_w = (raw_h + stride - 1) // stride, (raw_w + stride - 1) // stride
    itemsize = int(page_dt.itemsize)
    resize_bytes = pre_h * pre_w * 3 * itemsize if (sampled_h, sampled_w) != (pre_h, pre_w) else 0
    required_bytes = _linear_raw_proxy_workspace_bytes(
        raw_h, raw_w, pre_h, pre_w, itemsize=itemsize, use_memmap=use_memmap,
        needs_calib=needs_calib, needs_byteswap=needs_byteswap, is_luma=is_luma,
        out_dtype=out_dtype, orientation=orientation, decode_staging_bytes=decode_staging_bytes,
    )
    return (pre_h, pre_w, black_val, white_val, gamma_a, gamma_b, stride,
            use_memmap, needs_calib, is_u16, resize_bytes, required_bytes)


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
    threads = max(1, min(12, cpus // max(1, int(active_workers))))
    if threads < 2:
        from core.raw_native_demosaic import native_decode_threads
        with native_decode_threads(1):
            yield
        return
    with rawpy_openmp_threads(threads):
        yield


def _is_passthrough_processor(frame: Any) -> bool:
    from core.source_frames import _ExposureGain
    processor = getattr(frame, "processor", None)
    return isinstance(processor, _ExposureGain) and processor.gain == 1.0 and not processor.normalize


def unwrap_raw_proxy_source(frame: Any):
    """Return the underlying RAW ``SourceFrame`` if pixels are unaltered, else ``None``."""
    from core.image_loader import is_raw_source
    from core.source_frames import PreparedFrame, ProcessedFrame, RetainedFrame, SourceFrame
    current = frame
    while isinstance(current, ProcessedFrame):
        if isinstance(current, (PreparedFrame, RetainedFrame)) or not _is_passthrough_processor(current):
            return None
        current = current.source
    if type(current) is not SourceFrame:
        return None
    if (current.transforms or current.scale != 1.0 or not current.path or not current.fingerprint
            or current._rgb_tiff_offset is not None or len(current.shape) != 3 or current.shape[2] != 3
            or np.dtype(current.dtype) not in (np.dtype(np.uint8), np.dtype(np.uint16))):
        return None
    if not (current.raw_sensor_shape or current.linear_metadata is not None or is_raw_source(current.path)):
        return None
    return current


def is_raw_proxy_candidate(frame: Any) -> bool:
    """Return True when ``frame`` can be decoded via a RAW proxy."""
    return unwrap_raw_proxy_source(frame) is not None


def unwrap_jpeg_proxy_source(frame: Any):
    """The underlying single-scan JPEG ``SourceFrame`` if pixels are unaltered.

    Unlike the RAW proxy, a JPEG proxy tolerates spatial warp/crop/exposure
    processors on the chain (``unwrap_jpeg_geometry_chain`` re-applies them at
    half resolution); only a retained/resolved raster or an unrecognised
    processor disqualifies the source.
    """
    from core import openfocus_alignment as _oa
    from core.image_loader import _JPEG_EXTENSIONS
    from core.registration import PerspectiveWarp
    from core.source_frames import (
        PreparedFrame, ProcessedFrame, RetainedFrame, SourceFrame, _crop_pixels, _ExposureGain)
    current = frame
    while isinstance(current, ProcessedFrame):
        if isinstance(current, (PreparedFrame, RetainedFrame)):
            return None
        proc = current.processor
        if (isinstance(proc, (_ExposureGain, PerspectiveWarp))
                or (isinstance(proc, partial) and proc.func in (
                    _crop_pixels, _oa._ORIGINAL_APPLY_ALIGNMENT, _oa.apply_alignment,
                    _oa._ORIGINAL_APPLY_TRANSLATION, _oa.apply_translation))):
            current = current.source
            continue
        return None
    if type(current) is not SourceFrame:
        return None
    if (current.transforms or current.scale != 1.0 or not current.path or not current.fingerprint
            or os.path.splitext(current.path)[1].lower() not in _JPEG_EXTENSIONS
            or current._rgb_tiff_offset is not None
            or len(current.shape) != 3 or current.shape[2] != 3
            or np.dtype(current.dtype) != np.dtype(np.uint8)
            or current._jpeg_single_scan is not True or current.orientation != 1):
        return None
    return current


def unwrap_jpeg_geometry_chain(frame: Any):
    """Like :func:`unwrap_raw_geometry_chain` but rooted at a JPEG source."""
    return unwrap_geometry_chain(frame, unwrap_jpeg_proxy_source)


def unwrap_geometry_chain(frame: Any, tail, ignore=None) -> Optional[tuple[Any, tuple[Any, ...]]]:
    """Unwrap spatial warp/crop/exposure wrappers down to ``tail(current)``.

    A processor for which ``ignore`` is true is left out of the operations.
    """
    from core import openfocus_alignment as _oa
    from core.registration import PerspectiveWarp
    from core.source_frames import (
        PreparedFrame, ProcessedFrame, RetainedFrame, _crop_pixels, _ExposureGain,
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
        elif isinstance(proc, partial) and proc.func in (_oa._ORIGINAL_APPLY_ALIGNMENT, _oa.apply_alignment):
            ops.append(("openfocus_align", proc.keywords, current.shape))
        elif isinstance(proc, partial) and proc.func in (_oa._ORIGINAL_APPLY_TRANSLATION, _oa.apply_translation):
            ops.append(("openfocus_translate", proc.keywords, current.shape))
        elif ignore is None or not ignore(proc):
            return None
        current = current.source
    source = tail(current)
    if source is None:
        return None
    ops.reverse()
    return source, tuple(ops)


def unwrap_raw_geometry_chain(frame: Any, ignore=None) -> Optional[tuple[Any, tuple[Any, ...]]]:
    """Unwrap spatial warp/crop/exposure wrappers down to an unaltered RAW ``SourceFrame``."""
    return unwrap_geometry_chain(frame, unwrap_raw_proxy_source, ignore)


def apply_proxy_geometry_ops(
    proxy: np.ndarray, source_shape: tuple[int, ...],
    ops: Sequence[tuple[str, Any, tuple[int, ...]]], *, should_cancel=None,
) -> Optional[np.ndarray]:
    """Apply scaled spatial warps/crops to a downscaled proxy image."""
    if not ops:
        return proxy
    from core import openfocus_alignment as _oa
    cur = proxy
    cur_full_h, cur_full_w = int(source_shape[0]), int(source_shape[1])
    for kind, payload, out_shape in ops:
        _check_cancel(should_cancel)
        sx, sy = cur.shape[1] / float(max(1, cur_full_w)), cur.shape[0] / float(max(1, cur_full_h))
        if kind == "crop":
            px0 = max(0, min(cur.shape[1] - 1, int(round(int(payload["x"]) * sx))))
            py0 = max(0, min(cur.shape[0] - 1, int(round(int(payload["y"]) * sy))))
            pw, ph = max(1, int(round(int(payload["width"]) * sx))), max(1, int(round(int(payload["height"]) * sy)))
            cur = cur[py0:min(cur.shape[0], py0 + ph), px0:min(cur.shape[1], px0 + pw)]
            if (channels := payload.get("channels")) is not None and cur.ndim == 3:
                cur = cur[:, :, :channels]
            cur_full_h, cur_full_w = int(out_shape[0]), int(out_shape[1])
        elif kind == "perspective":
            dst_full_w, dst_full_h = int(payload.dsize[0]), int(payload.dsize[1])
            pw, ph = max(1, int(round(dst_full_w * sx))), max(1, int(round(dst_full_h * sy)))
            M = np.asarray(payload.matrix, dtype=np.float64).reshape(3, 3)
            M_proxy = np.diag([sx, sy, 1.0]) @ M @ np.diag([1.0 / sx, 1.0 / sy, 1.0])
            cur = cv2.warpPerspective(cur, M_proxy, (pw, ph), flags=cv2.INTER_LINEAR,
                                      borderMode=cv2.BORDER_CONSTANT)
            cur_full_h, cur_full_w = dst_full_h, dst_full_w
        elif kind == "openfocus_align":
            f8 = payload["transform"].f8
            f8_proxy = (float(f8[0]) * sx, float(f8[1]) * sy, float(f8[2]) * sx, float(f8[3]) * sy,
                        float(f8[4]), float(f8[5]), float(f8[6]), float(f8[7]))
            cur = _oa._warp_alignment(cur, f8_proxy, should_cancel)
            cur_full_h, cur_full_w = int(out_shape[0]), int(out_shape[1])
        elif kind == "openfocus_translate":
            transform = payload["transform"]
            M_proxy = np.array([[1.0, 0.0, float(transform.dx) * sx],
                                [0.0, 1.0, float(transform.dy) * sy]], dtype=np.float32)
            cur = cv2.warpAffine(cur, M_proxy, (cur.shape[1], cur.shape[0]),
                                 flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                                 borderMode=cv2.BORDER_CONSTANT)
            cur_full_h, cur_full_w = int(out_shape[0]), int(out_shape[1])
        elif kind == "exposure":
            if payload.gain is None or (isinstance(payload.gain, tuple) and cur.ndim != 3):
                return None
            if payload.normalize and cur.dtype != np.float32:
                scale = np.float32(255.0 / 65535.0) if cur.dtype == np.uint16 else np.float32(1.0)
                cur = cur.astype(np.float32) * scale
            if payload.gain != 1.0:
                cur = payload.preview(cur, is_display=False, linear_metadata=None)
                if cur is None:
                    return None
            cur_full_h, cur_full_w = int(out_shape[0]), int(out_shape[1])
        else:
            return None
    return cur


@lru_cache(maxsize=64)
def _luma_lut(
    black_val: float, white_val: float, gamma_a: float,
    gamma_b: float, exp_shift: float, dtype_str: str,
) -> np.ndarray:
    """Build a 65536-entry sensor-to-luma lookup table preserving fractional endpoints."""
    out_dtype = np.dtype(dtype_str)
    max_out = float(np.iinfo(out_dtype).max)
    denom = float(max(1.0, float(white_val) - float(black_val)))
    codes = np.arange(65536, dtype=np.float64)
    if gamma_a <= 1.0 and exp_shift == 1.0:
        return np.minimum(
            np.rint(np.maximum(codes - float(black_val), 0.0) * (max_out / denom)), max_out,
        ).astype(out_dtype)
    x = np.clip((codes - float(black_val)) / denom, 0.0, 1.0)
    if exp_shift != 1.0:
        x = np.clip(x * exp_shift, 0.0, 1.0)
    if gamma_a > 1.0:
        if gamma_b > 0.0:
            threshold = 0.04045 / gamma_b
            y = np.where(x <= threshold, x * gamma_b,
                         1.055 * np.power(np.maximum(x, threshold), 1.0 / gamma_a) - 0.055)
        else:
            y = np.power(x, 1.0 / gamma_a)
        x = np.clip(y, 0.0, 1.0)
    return np.rint(x * max_out).clip(0.0, max_out).astype(out_dtype)


def _proxy_target_dims(src_h: int, src_w: int, target_width: Optional[int]) -> tuple[int, int]:
    if target_width is None or target_width <= 0 or src_w <= target_width:
        return src_h, src_w
    scale = float(target_width) / float(src_w)
    return max(1, int(round(src_h * scale))), max(1, int(round(src_w * scale)))


def _handle_proxy_exc(exc: Exception, should_cancel) -> None:
    from core.registration import RegistrationCancelled
    from core.resource_policy import ResourceLimitError
    if isinstance(exc, (RegistrationCancelled, ResourceLimitError)):
        raise exc
    if should_cancel is not None and should_cancel():
        raise RegistrationCancelled() from exc


def _read_linear_raw_tiff_proxy(
    source, target_width: Optional[int], *, is_luma: bool, dtype: np.dtype, should_cancel,
) -> Optional[np.ndarray]:
    """Fast direct ``tifffile`` reader for ``LinearRaw`` DNGs (photometric=34892)."""
    if os.path.splitext(source.path)[1].lower() not in (".dng", ".tif", ".tiff"):
        return None
    import tifffile
    from core.image_loader import _apply_orientation_value
    from core.resource_policy import require_memory

    _check_cancel(should_cancel)
    try:
        with tifffile.TiffFile(source.path) as tif:
            found = _probe_linear_direct_header_from_tif(tif)
            if found is None or (not is_luma and source.linear_metadata is None):
                return None
            direct_info, raw_page = found
            raw_h, raw_w, orientation = direct_info.height, direct_info.width, direct_info.orientation
            if raw_h <= 0 or raw_w <= 0:
                return None
            oriented_h, oriented_w = (raw_w, raw_h) if orientation in (5, 6, 7, 8) else (raw_h, raw_w)
            if (oriented_h, oriented_w) != tuple(source.shape[:2]):
                return None
            out_dtype, page_dtype = np.dtype(dtype), np.dtype(raw_page.dtype)
            needs_byteswap = not page_dtype.newbyteorder(direct_info.byteorder).isnative
            staging_bytes = _linear_raw_decode_staging_bytes(
                raw_page, raw_h, raw_w, int(page_dtype.itemsize), needs_byteswap=needs_byteswap)
            (pre_h, pre_w, black_val, white_val, gamma_a, gamma_b, stride, use_memmap,
             needs_calib, is_u16, resize_bytes, required_bytes) = _linear_raw_proxy_plan(
                source, direct_info, bool(raw_page.is_memmappable), page_dtype, target_width,
                is_luma=is_luma, out_dtype=out_dtype, decode_staging_bytes=staging_bytes)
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
        _handle_proxy_exc(exc, should_cancel)
        return None

    _check_cancel(should_cancel)
    sampled_is_u16 = sampled.dtype.kind == "u" and sampled.dtype.itemsize == 2
    if sampled_is_u16 and sampled.dtype != np.dtype(np.uint16):
        if sampled.flags.writeable:
            sampled.byteswap(inplace=True)
            sampled = sampled.view(np.uint16)
        else:
            require_memory(int(sampled.nbytes) + resize_bytes)
            sampled = np.ascontiguousarray(sampled, dtype=np.uint16)
    is_bgr = False
    if sampled_is_u16 and needs_calib:
        lut_u16 = _luma_lut(float(black_val), float(white_val), gamma_a, gamma_b, 1.0, np.dtype(np.uint16).str)
        if not sampled.flags.writeable and not reserved_readonly_calib:
            require_memory(int(sampled.nbytes) + resize_bytes)
        dst = sampled if sampled.flags.writeable else np.empty_like(sampled)
        from core._native import load_native
        lut_fn = getattr(load_native(), "of_lut_swap_bgr_u16", None)
        if lut_fn is not None and sampled.flags.aligned:
            lut_fn(sampled, dst, lut_u16, 0, -1, 1)
            is_bgr = True
        else:
            rows, cols = sampled.shape[:2]
            chunk_rows = max(1, _CALIBRATE_STRIP_PIXELS // max(1, cols * 3))
            for r0 in range(0, rows, chunk_rows):
                r1 = min(rows, r0 + chunk_rows)
                np.take(lut_u16, sampled[r0:r1], out=dst[r0:r1])
        sampled = dst
        del dst
    if (sampled.shape[0], sampled.shape[1]) != (pre_h, pre_w):
        sampled = cv2.resize(sampled, (pre_w, pre_h), interpolation=cv2.INTER_AREA)
    if orientation != 1:
        sampled = _apply_orientation_value(sampled, orientation)
    if is_bgr:
        out = cv2.cvtColor(sampled, cv2.COLOR_BGR2GRAY) if is_luma else sampled
    else:
        out = cv2.cvtColor(sampled, cv2.COLOR_RGB2GRAY if is_luma else cv2.COLOR_RGB2BGR)
    del sampled
    if out.dtype != out_dtype:
        if out.dtype == np.uint16 and out_dtype == np.uint8:
            out = np.right_shift(out, 8).astype(np.uint8)
        else:
            scale = float(np.iinfo(out_dtype).max) / float(np.iinfo(out.dtype).max)
            out = np.rint(out.astype(np.float32) * scale).astype(out_dtype)
    return out


def _raw_oriented_shape(sizes) -> tuple[int, int, int]:
    width, height, aspect = int(sizes.width), int(sizes.height), float(sizes.pixel_aspect)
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
    desc = desc_raw.decode("ascii", errors="ignore") if isinstance(desc_raw, bytes) else str(desc_raw)
    sites: dict[str, list[tuple[int, int]]] = {"R": [], "G": [], "B": []}
    for r in range(2):
        for c in range(2):
            idx = int(pattern[r, c])
            if not (0 <= idx < len(desc)) or desc[idx] not in sites:
                return None
            sites[desc[idx]].append((r, c))
    if len(sites["R"]) != 1 or len(sites["G"]) != 2 or len(sites["B"]) != 1:
        return None
    return sites["R"][0], sites["G"][0], sites["G"][1], sites["B"][0]


def _bayer_wb_multipliers(raw, cfg, *, linear_mode: bool) -> tuple[float, float, float]:
    """Return ``(wb_r, 1.0, wb_b)`` white balance ratios honoring ``cfg``."""
    if linear_mode:
        return (1.0, 1.0, 1.0)
    from core.raw_develop import compute_custom_wb_multipliers
    cam_wb, day_wb = getattr(raw, "camera_whitebalance", None), getattr(raw, "daylight_whitebalance", None)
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
    g_wb = 0.5 * (arr[1] + arr[3]) if len(arr) >= 4 and math.isfinite(arr[3]) and arr[3] > 0.0 else arr[1]
    if g_wb <= 0.0 or not math.isfinite(g_wb):
        return (1.0, 1.0, 1.0)
    return (min(max(arr[0] / g_wb, 0.05), 20.0), 1.0, min(max(arr[2] / g_wb, 0.05), 20.0))


def _shift_edge(arr: np.ndarray, axis: int, forward: bool) -> np.ndarray:
    out = np.empty_like(arr)
    if axis == 1:
        if forward:
            out[:, :-1], out[:, -1] = arr[:, 1:], arr[:, -1]
        else:
            out[:, 1:], out[:, 0] = arr[:, :-1], arr[:, 0]
    elif forward:
        out[:-1, :], out[-1, :] = arr[1:, :], arr[-1, :]
    else:
        out[1:, :], out[0, :] = arr[:-1, :], arr[0, :]
    return out


def _bayer_green_full_pair(
    vis: np.ndarray, lut_g0: np.ndarray, lut_g1: np.ndarray,
    green_coords: tuple[tuple[int, int], tuple[int, int]],
) -> np.ndarray:
    """Bilinearly fill Bayer green sites to full resolution without WB zipper."""
    out = np.empty(vis.shape, dtype=lut_g0.dtype)
    (r0, c0), (r1, c1) = green_coords
    g0, g1 = lut_g0[vis[r0::2, c0::2]], lut_g1[vis[r1::2, c1::2]]
    out[r0::2, c0::2], out[r1::2, c1::2] = g0, g1
    g0_w, g1_w = g0.astype(np.uint32), g1.astype(np.uint32)
    c_top = 0 if (r0 == 0 and c0 == 1) else 1
    out[0::2, c_top::2] = ((g0_w + _shift_edge(g0_w, 1, c_top == 1) + g1_w + _shift_edge(g1_w, 0, False) + 2) >> 2).astype(lut_g0.dtype)
    out[1::2, (1 - c_top)::2] = ((g1_w + _shift_edge(g1_w, 1, c_top == 0) + g0_w + _shift_edge(g0_w, 0, True) + 2) >> 2).astype(lut_g0.dtype)
    return out


def _bayer_luma_proxy(
    vis: np.ndarray, layout: tuple[tuple[int, int], tuple[int, int], tuple[int, int], tuple[int, int]],
    blacks: tuple[float, float, float, float], white_val: float, wb_rgb: tuple[float, float, float],
    exp_shift: float, gamma_a: float, gamma_b: float, out_dtype: np.dtype,
    *, full_res: bool, require_memory_fn,
) -> np.ndarray:
    """Compute Rec.601 weighted RGBG Bayer luma proxy at half or full resolution."""
    h, w = vis.shape
    wb_r, _, wb_b = wb_rgb
    srgb_lut = _luma_lut(0, 65535, gamma_a, gamma_b, 1.0, out_dtype.str)
    if not full_res and vis.dtype == np.uint16 and out_dtype in (np.uint8, np.uint16):
        from core._native import load_native
        if (fn := getattr(load_native(), "of_io_bayer_luma_half", None)) is not None:
            gh, gw = vis[layout[0][0]::2, layout[0][1]::2].shape
            out = np.empty((gh, gw), dtype=out_dtype)
            (rr, rc), (g0r, g0c), (g1r, g1c), (br, bc) = layout
            fn(vis, rr, rc, g0r, g0c, g1r, g1c, br, bc,
               float(blacks[0]), float(blacks[1]), float(blacks[2]), float(blacks[3]),
               float(white_val), float(wb_r), float(wb_b), float(exp_shift), srgb_lut, out, 0)
            return out
    if full_res and vis.dtype == np.uint16 and out_dtype in (np.uint8, np.uint16):
        (rr, rc), (g0r, g0c), (g1r, g1c), (br, bc) = layout
        layout_ok = (
            h > 0 and w > 0 and h % 2 == 0 and w % 2 == 0
            and all(0 <= v <= 1 for pos in layout for v in pos)
            and len({(rr, rc), (g0r, g0c), (g1r, g1c), (br, bc)}) == 4
        )
        if layout_ok:
            from core._native import load_native
            native = load_native()
            prep = getattr(native, "of_raw_bayer_luma_full_prepare", None) if native is not None else None
            apply = getattr(native, "of_raw_bayer_luma_full_apply", None) if native is not None else None
            if prep is not None and apply is not None:
                gh, gw = h // 2, w // 2
                chroma_half = np.empty((gh, gw), dtype=np.int16)
                g_full = np.empty((h, w), dtype=np.uint16)
                lut_g0 = _luma_lut(float(blacks[1]), float(white_val), 1.0, 0.0, exp_shift, np.dtype(np.uint16).str)
                lut_g1 = _luma_lut(float(blacks[2]), float(white_val), 1.0, 0.0, exp_shift, np.dtype(np.uint16).str)
                prep(vis, chroma_half, g_full, lut_g0, lut_g1,
                     rr, rc, g0r, g0c, g1r, g1c, br, bc,
                     float(blacks[0]), float(blacks[1]), float(blacks[2]), float(blacks[3]),
                     float(white_val), float(wb_r), float(wb_b), float(exp_shift), 0)
                require_memory_fn(h * w * (4 + out_dtype.itemsize))
                chroma_full = cv2.resize(chroma_half, (w, h), interpolation=cv2.INTER_LINEAR)
                del chroma_half
                out = np.empty((h, w), dtype=out_dtype)
                apply(g_full, chroma_full, srgb_lut, out, 0)
                return out
    r_lin, g0_lin, g1_lin, b_lin = (
        np.clip((vis[r::2, c::2].astype(np.float32) - np.float32(blk))
                * np.float32(wb * exp_shift / max(1.0, white_val - blk)), 0.0, 1.0)
        for (r, c), blk, wb in zip(layout, blacks, (wb_r, 1.0, 1.0, wb_b))
    )
    if not full_res:
        luma = np.float32(0.299) * r_lin + np.float32(0.587 * 0.5) * (g0_lin + g1_lin) + np.float32(0.114) * b_lin
        del r_lin, g0_lin, g1_lin, b_lin
        np.clip(luma, 0.0, 1.0, out=luma)
        return srgb_lut[np.rint(luma * np.float32(65535.0)).astype(np.uint16)]
    g_avg = (g0_lin + g1_lin) * np.float32(0.5)
    del g0_lin, g1_lin
    chroma_half = np.rint(
        (np.float32(0.299) * (r_lin - g_avg) + np.float32(0.114) * (b_lin - g_avg)) * np.float32(65535.0)
    ).astype(np.int16)
    del r_lin, b_lin, g_avg
    require_memory_fn(h * w * (4 + out_dtype.itemsize))
    chroma_full = cv2.resize(chroma_half, (w, h), interpolation=cv2.INTER_LINEAR)
    del chroma_half
    lut_g0 = _luma_lut(float(blacks[1]), float(white_val), 1.0, 0.0, exp_shift, np.dtype(np.uint16).str)
    lut_g1 = _luma_lut(float(blacks[2]), float(white_val), 1.0, 0.0, exp_shift, np.dtype(np.uint16).str)
    g_full = _bayer_green_full_pair(vis, lut_g0, lut_g1, (layout[1], layout[2]))
    out = np.empty((h, w), dtype=out_dtype)
    for y0 in range(0, h, 512):
        y1 = min(h, y0 + 512)
        lin_blk = g_full[y0:y1].astype(np.int32)
        lin_blk += chroma_full[y0:y1]
        np.clip(lin_blk, 0, 65535, out=lin_blk)
        out[y0:y1] = srgb_lut[lin_blk]
    return out


def _proxy_gamma_exp(source, cfg):
    """(gamma_a, gamma_b, exposure shift) for a proxy decode under ``cfg``."""
    if source.linear_metadata is not None:
        return 1.0, 0.0, 1.0
    from core.raw_develop import _COLOR_SPACE_GAMMA
    gamma_a, gamma_b = _COLOR_SPACE_GAMMA.get(cfg.output_color, (2.4, 12.92))
    return gamma_a, gamma_b, float(2.0 ** cfg.exposure_ev) if abs(cfg.exposure_ev) > 1e-6 else 1.0


def _mono_luma_proxy(
    mono: np.ndarray, black_val: float, white_val: float, exp_shift: float,
    gamma_a: float, gamma_b: float, out_dtype,
) -> np.ndarray:
    """Rec.601 monochrome RAW proxy luma; native full-res path with NumPy fallback."""
    out_dtype = np.dtype(out_dtype)
    lut = _luma_lut(0, 65535, gamma_a, gamma_b, 1.0, out_dtype.str)
    if (mono.dtype == np.uint16 and mono.ndim == 2 and mono.shape[0] > 0 and mono.shape[1] > 0
            and out_dtype in (np.dtype(np.uint8), np.dtype(np.uint16))
            and (mono.shape[0] <= 1 or mono.strides[0] != 0)
            and (mono.shape[1] <= 1 or mono.strides[1] != 0)):
        scale = exp_shift / max(1.0, white_val - black_val)
        if (math.isfinite(black_val) and math.isfinite(white_val) and math.isfinite(exp_shift)
                and math.isfinite(float(np.float32(scale)))):
            from core._native import load_native
            native = load_native()
            fn = getattr(native, "of_io_mono_luma_full", None) if native is not None else None
            if fn is not None:
                out = np.empty(mono.shape, dtype=out_dtype)
                fn(mono, lut, out, float(black_val), float(white_val), float(exp_shift), 0)
                return out
    linear = np.clip((mono.astype(np.float32) - np.float32(black_val))
                     * np.float32(exp_shift / max(1.0, white_val - black_val)), 0.0, 1.0)
    return lut[np.rint(linear * np.float32(65535.0)).astype(np.uint16)]


def _xtrans_colors(raw) -> Optional[np.ndarray]:
    """Channel indices (0=R, 1=G, 2=B) of a 6x6 X-Trans pattern, or None."""
    try:
        if raw.raw_type != raw.raw_type.Flat or int(raw.num_colors) != 3:
            return None
    except (AttributeError, TypeError, ValueError):
        return None
    pattern = getattr(raw, "raw_pattern", None)
    if pattern is None or np.shape(pattern) != (6, 6):
        return None
    desc_raw = getattr(raw, "color_desc", b"")
    desc = desc_raw.decode("ascii", errors="ignore") if isinstance(desc_raw, bytes) else str(desc_raw)
    colors = np.empty((6, 6), dtype=np.uint8)
    for row in range(6):
        for col in range(6):
            index = int(pattern[row, col])
            if not (0 <= index < len(desc)) or desc[index] not in "RGB":
                return None
            colors[row, col] = "RGB".index(desc[index])
    return colors


def _xtrans_luma_proxy(
    vis: np.ndarray, colors: np.ndarray, blacks: tuple[float, float, float], white_val: float,
    wb_rgb: tuple[float, float, float], exp_shift: float, gamma_a: float, gamma_b: float,
    out_dtype: np.dtype, *, require_memory_fn,
) -> np.ndarray:
    """Half-resolution Rec.601 luma from 2x2-block channel means of an X-Trans mosaic."""
    h, w = vis.shape
    gh, gw = h // 2, w // 2
    srgb_lut = _luma_lut(0, 65535, gamma_a, gamma_b, 1.0, out_dtype.str)
    if vis.dtype == np.uint16 and out_dtype in (np.uint8, np.uint16):
        from core._native import load_native
        if (fn := getattr(load_native(), "of_io_xtrans_luma_half", None)) is not None:
            require_memory_fn(gh * gw * out_dtype.itemsize)
            out = np.empty((gh, gw), dtype=out_dtype)
            fn(vis, np.ascontiguousarray(colors, dtype=np.uint8),
               float(blacks[0]), float(blacks[1]), float(blacks[2]),
               float(white_val), float(wb_rgb[0]), float(wb_rgb[1]), float(wb_rgb[2]),
               float(exp_shift), srgb_lut, out, 0)
            return out
    require_memory_fn(h * w * 8)
    blocks = vis[:gh * 2, :gw * 2].reshape(gh, 2, gw, 2).astype(np.float32)
    chan = np.tile(colors, (gh // 3 + 1, gw // 3 + 1))[:h, :w][:gh * 2, :gw * 2].reshape(gh, 2, gw, 2)
    sums, counts = [], []
    for channel in range(3):
        selected = chan == channel
        sums.append(np.where(selected, blocks, 0.0).sum(axis=(1, 3)))
        counts.append(selected.sum(axis=(1, 3)))
    green_mean = sums[1] / np.maximum(counts[1], 1)
    luma = np.float32(0.0)
    for channel, weight in enumerate((np.float32(0.299), np.float32(0.587), np.float32(0.114))):
        mean = np.where(counts[channel] > 0, sums[channel] / np.maximum(counts[channel], 1), green_mean)
        mean = (mean - np.float32(blacks[channel])) * np.float32(
            wb_rgb[channel] * exp_shift / max(1.0, white_val - blacks[channel]))
        luma += weight * np.clip(mean, 0.0, 1.0)
    np.clip(luma, 0.0, 1.0, out=luma)
    srgb_lut = _luma_lut(0, 65535, gamma_a, gamma_b, 1.0, out_dtype.str)
    return srgb_lut[np.rint(luma * np.float32(65535.0)).astype(np.uint16)]


def _bayer_rgb_proxy(
    vis: np.ndarray, layout: tuple, blacks: tuple[float, float, float, float], white_val: float,
    wb_rgb: tuple[float, float, float], exp_shift: float, gamma_a: float, gamma_b: float,
    out_dtype: np.dtype, *, require_memory_fn,
) -> np.ndarray:
    """Half-resolution BGR site proxy of a 2x2 Bayer mosaic, matching postprocess channel order."""
    from core.image_loader import _exchange_red_blue
    srgb_lut = _luma_lut(0, 65535, gamma_a, gamma_b, 1.0, out_dtype.str)
    if vis.dtype == np.uint16 and out_dtype in (np.uint8, np.uint16):
        from core._native import load_native
        if (fn := getattr(load_native(), "of_io_bayer_bgr_half", None)) is not None:
            gh, gw = vis[layout[0][0]::2, layout[0][1]::2].shape
            require_memory_fn(gh * gw * 3 * out_dtype.itemsize)
            out = np.empty((gh, gw, 3), dtype=out_dtype)
            (rr, rc), (g0r, g0c), (g1r, g1c), (br, bc) = layout
            fn(vis, rr, rc, g0r, g0c, g1r, g1c, br, bc,
               float(blacks[0]), float(blacks[1]), float(blacks[2]), float(blacks[3]),
               float(white_val), float(wb_rgb[0]), float(wb_rgb[2]), float(exp_shift), srgb_lut, out, 0)
            return out
    require_memory_fn(vis.size * 12)

    def _plane(site, blk, wb):
        return np.clip((vis[site[0]::2, site[1]::2].astype(np.float32) - np.float32(blk))
                       * np.float32(wb * exp_shift / max(1.0, white_val - blk)), 0.0, 1.0)

    green = (_plane(layout[1], blacks[1], 1.0) + _plane(layout[2], blacks[2], 1.0)) * np.float32(0.5)
    planes = [_plane(layout[0], blacks[0], wb_rgb[0]), green, _plane(layout[3], blacks[3], wb_rgb[2])]
    rgb = np.stack([srgb_lut[np.rint(plane * np.float32(65535.0)).astype(np.uint16)] for plane in planes], axis=-1)
    _exchange_red_blue(rgb)
    return rgb


def _convert_u8_u16(arr: np.ndarray, out_dtype: np.dtype) -> np.ndarray:
    if arr.dtype == out_dtype:
        return arr
    if arr.dtype == np.uint16 and out_dtype == np.uint8:
        return np.right_shift(arr, 8).astype(np.uint8)
    return arr.astype(np.uint16) << 8


def _decode_raw_proxy(
    frame: Any, target_width: Optional[int], out_dtype: np.dtype, should_cancel, *, is_luma: bool,
) -> Optional[np.ndarray]:
    source = unwrap_raw_proxy_source(frame)
    if source is None:
        return None
    _check_cancel(should_cancel)
    source.validate_source()
    linear_proxy = _read_linear_raw_tiff_proxy(
        source, target_width, is_luma=is_luma, dtype=out_dtype, should_cancel=should_cancel)
    if linear_proxy is not None:
        return linear_proxy
    from core.image_loader import RAWPY_AVAILABLE, _apply_orientation_value, _exchange_red_blue, rgb_to_bgr
    if not RAWPY_AVAILABLE:
        return None
    import rawpy
    from core.raw_develop import (
        _COLOR_SPACE_GAMMA, balanced_linear_kwargs, build_linear_rawpy_postprocess_kwargs,
        build_rawpy_postprocess_kwargs, linear_demosaic_balance, load_raw_develop_settings,
        undo_linear_balance,
    )
    from core.raw_sessions import open_unpacked_raw
    from core.resource_policy import raw_decode_bytes, raw_sensor_shape, require_memory

    cfg = getattr(source, '_raw_develop_override', None) or load_raw_develop_settings()
    try:
        with open_unpacked_raw(source.path, cfg, rawpy_module=rawpy,
                               keep_stamp=source.fingerprint) as (raw, opened_path, unpacked, retain):
            _check_cancel(should_cancel)
            sizes = raw.sizes
            oriented_h, oriented_w, orientation = _raw_oriented_shape(sizes)
            if (oriented_h, oriented_w) != tuple(source.shape[:2]):
                return None
            out_h, out_w = _proxy_target_dims(oriented_h, oriented_w, target_width)
            sensor_h, sensor_w = raw_sensor_shape(sizes)
            file_bytes = os.path.getsize(opened_path)
            est_out = ((oriented_h + 1) // 2) * ((oriented_w + 1) // 2) * 6
            require_memory(raw_decode_bytes(sensor_w, sensor_h, est_out, file_bytes))
            _check_cancel(should_cancel)
            if not unpacked:
                raw.unpack()
            _check_cancel(should_cancel)
            is_cfa = raw.raw_type == rawpy.RawType.Flat
            layout = _bayer_rgb_layout(raw) if is_cfa else None
            if is_luma:
                if (layout is None and is_cfa and int(raw.num_colors) == 1
                        and int(sizes.width) % 2 == 0 and int(sizes.height) % 2 == 0
                        and math.isclose(float(sizes.pixel_aspect), 1.0, abs_tol=1e-6)
                        and (vis := np.asarray(raw.raw_image_visible)).shape == (int(sizes.height), int(sizes.width))
                        and vis.dtype == np.uint16):
                    black_arr = np.asarray(raw.black_level_per_channel, dtype=np.float64)
                    black_val = float(black_arr[0]) if black_arr.size and math.isfinite(float(black_arr[0])) else 0.0
                    white_val = float(raw.white_level)
                    if not math.isfinite(white_val) or white_val <= black_val:
                        white_val = 65535.0
                    if source.linear_metadata is not None:
                        gamma_a, gamma_b, exp_shift = 1.0, 0.0, 1.0
                    else:
                        gamma_a, gamma_b = _COLOR_SPACE_GAMMA.get(cfg.output_color, (2.4, 12.92))
                        exp_shift = float(2.0 ** cfg.exposure_ev) if abs(cfg.exposure_ev) > 1e-6 else 1.0
                    pre_h, pre_w = (out_w, out_h) if orientation in (5, 6, 7, 8) else (out_h, out_w)
                    mono = vis if pre_w > (int(sizes.width) // 2) else vis[::2, ::2]
                    require_memory(mono.size * 4)
                    mono = _mono_luma_proxy(
                        mono, black_val, white_val, exp_shift, gamma_a, gamma_b, out_dtype)
                    if (mono.shape[0], mono.shape[1]) != (pre_h, pre_w):
                        mono = cv2.resize(mono, (pre_w, pre_h), interpolation=cv2.INTER_AREA)
                    if orientation != 1:
                        mono = _apply_orientation_value(mono, orientation)
                    _check_cancel(should_cancel)
                    # Only the sensor was read, so a later full develop of this
                    # file may start from this session instead of unpacking again.
                    retain()
                    return mono
                if (layout is not None and int(sizes.width) % 2 == 0 and int(sizes.height) % 2 == 0
                        and math.isclose(float(sizes.pixel_aspect), 1.0, abs_tol=1e-6) and is_cfa):
                    vis = np.asarray(raw.raw_image_visible)
                    if vis.shape == (int(sizes.height), int(sizes.width)) and vis.dtype == np.uint16:
                        black_arr = np.asarray(raw.black_level_per_channel, dtype=np.float64)
                        pat = raw.raw_pattern

                        def _site_black(pos: tuple[int, int]) -> float:
                            ch_idx = int(pat[pos[0], pos[1]])
                            return float(black_arr[ch_idx]) if ch_idx < black_arr.size and math.isfinite(float(black_arr[ch_idx])) else 0.0

                        blacks = (_site_black(layout[0]), _site_black(layout[1]),
                                  _site_black(layout[2]), _site_black(layout[3]))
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
                        green = _bayer_luma_proxy(
                            vis, layout, blacks, white_val, wb_rgb, exp_shift, gamma_a, gamma_b,
                            out_dtype, full_res=pre_w > (int(sizes.width) // 2), require_memory_fn=require_memory)
                        if (green.shape[0], green.shape[1]) != (pre_h, pre_w):
                            green = cv2.resize(green, (pre_w, pre_h), interpolation=cv2.INTER_AREA)
                        if orientation != 1:
                            green = _apply_orientation_value(green, orientation)
                        _check_cancel(should_cancel)
                        # Only the sensor was read, so a later full develop of this
                        # file may start from this session instead of unpacking again.
                        retain()
                        return green
                if (is_cfa and int(raw.num_colors) == 3 and np.shape(raw.raw_pattern) == (6, 6)
                        and int(sizes.width) % 2 == 0 and int(sizes.height) % 2 == 0
                        and math.isclose(float(sizes.pixel_aspect), 1.0, abs_tol=1e-6)):
                    vis = np.asarray(raw.raw_image_visible)
                    if vis.shape == (int(sizes.height), int(sizes.width)) and vis.dtype == np.uint16 \
                            and (colors := _xtrans_colors(raw)) is not None:
                        black_arr = np.asarray(raw.black_level_per_channel, dtype=np.float64)
                        blacks = tuple(float(black_arr[c]) if c < black_arr.size and math.isfinite(float(black_arr[c])) else 0.0 for c in range(3))
                        white_val = float(raw.white_level)
                        if not math.isfinite(white_val) or white_val <= max(blacks):
                            white_val = 65535.0
                        gamma_a, gamma_b, exp_shift = _proxy_gamma_exp(source, cfg)
                        wb_rgb = _bayer_wb_multipliers(raw, cfg, linear_mode=(source.linear_metadata is not None))
                        pre_h, pre_w = (out_w, out_h) if orientation in (5, 6, 7, 8) else (out_h, out_w)
                        luma = _xtrans_luma_proxy(vis, colors, blacks, white_val, wb_rgb, exp_shift, gamma_a, gamma_b, out_dtype, require_memory_fn=require_memory)
                        if (luma.shape[0], luma.shape[1]) != (pre_h, pre_w):
                            luma = cv2.resize(luma, (pre_w, pre_h), interpolation=cv2.INTER_AREA)
                        if orientation != 1:
                            luma = _apply_orientation_value(luma, orientation)
                        _check_cancel(should_cancel)
                        # Only the sensor was read, so a later full develop of this
                        # file may start from this session instead of unpacking again.
                        retain()
                        return luma
            else:
                if (layout is not None and int(sizes.width) % 2 == 0 and int(sizes.height) % 2 == 0
                        and math.isclose(float(sizes.pixel_aspect), 1.0, abs_tol=1e-6)):
                    vis = np.asarray(raw.raw_image_visible)
                    if vis.shape == (int(sizes.height), int(sizes.width)) and vis.dtype == np.uint16:
                        black_arr = np.asarray(raw.black_level_per_channel, dtype=np.float64)

                        def _site_black(pos: tuple[int, int]) -> float:
                            ch_idx = int(raw.raw_pattern[pos[0], pos[1]])
                            return float(black_arr[ch_idx]) if ch_idx < black_arr.size and math.isfinite(float(black_arr[ch_idx])) else 0.0

                        blacks = (_site_black(layout[0]), _site_black(layout[1]),
                                  _site_black(layout[2]), _site_black(layout[3]))
                        white_val = float(raw.white_level)
                        if not math.isfinite(white_val) or white_val <= max(blacks):
                            white_val = 65535.0
                        gamma_a, gamma_b, exp_shift = _proxy_gamma_exp(source, cfg)
                        wb_rgb = _bayer_wb_multipliers(raw, cfg, linear_mode=(source.linear_metadata is not None))
                        pre_h, pre_w = (out_w, out_h) if orientation in (5, 6, 7, 8) else (out_h, out_w)
                        rgb = _bayer_rgb_proxy(vis, layout, blacks, white_val, wb_rgb, exp_shift, gamma_a, gamma_b, out_dtype, require_memory_fn=require_memory)
                        if (rgb.shape[0], rgb.shape[1]) != (pre_h, pre_w):
                            rgb = cv2.resize(rgb, (pre_w, pre_h), interpolation=cv2.INTER_AREA)
                        if orientation != 1:
                            rgb = _apply_orientation_value(rgb, orientation)
                        _check_cancel(should_cancel)
                        # Only the sensor was read, so a later full develop of this
                        # file may start from this session instead of unpacking again.
                        retain()
                        return rgb
            even_2x2 = (is_cfa and int(sizes.width) % 2 == 0 and int(sizes.height) % 2 == 0
                        and int(raw.num_colors) == 3)
            half_scale = ((even_2x2 and np.shape(raw.raw_pattern) == (2, 2))
                          or (is_cfa and np.shape(raw.raw_pattern) == (6, 6)
                              and (is_luma or even_2x2)))
            if not half_scale:
                require_memory(raw_decode_bytes(sensor_w, sensor_h, oriented_h * oriented_w * 6, file_bytes))
            _check_cancel(should_cancel)
            bps = 8 if (out_dtype == np.uint8 and source.linear_metadata is None) else 16
            if source.linear_metadata is not None:
                post_kwargs = build_linear_rawpy_postprocess_kwargs(
                    None if cfg.is_default() else cfg, half_size=half_scale, rawpy_module=rawpy)
            else:
                cam_wb = getattr(raw, "camera_whitebalance", None) if cfg.wb_mode == "custom" else None
                post_kwargs = build_rawpy_postprocess_kwargs(
                    cfg, bps=bps, half_size=half_scale, camera_wb=cam_wb, rawpy_module=rawpy)
            if is_luma:
                linear_enum = getattr(getattr(rawpy, "DemosaicAlgorithm", None), "LINEAR", None)
                if linear_enum is not None and getattr(linear_enum, "isSupported", True):
                    post_kwargs["demosaic_algorithm"] = linear_enum
            balance = (linear_demosaic_balance(source.linear_metadata.as_shot_neutral, post_kwargs, rawpy_module=rawpy)
                       if source.linear_metadata is not None and is_cfa and int(raw.num_colors) == 3 else None)
            if balance is not None:
                post_kwargs = balanced_linear_kwargs(post_kwargs, balance, rawpy_module=rawpy)
            with rawpy_openmp_threads():
                rgb = raw.postprocess(**post_kwargs)
            white_scale = 1.0
            if balance is not None:
                rgb = undo_linear_balance(rgb, balance, bgr=not is_luma, should_cancel=should_cancel)
            elif source.linear_metadata is not None:
                black_arr = np.asarray(raw.black_level_per_channel, dtype=np.float64)
                white_net = float(raw.white_level) - float(black_arr.min())
                if math.isfinite(white_net) and 0 < white_net < 65535.0:
                    white_scale = 65535.0 / white_net
    except Exception as exc:
        _handle_proxy_exc(exc, should_cancel)
        return None
    _check_cancel(should_cancel)
    if white_scale != 1.0:
        if is_luma:
            rgb = np.minimum(np.rint(rgb.astype(np.float32) * white_scale), 65535.0).astype(np.uint16)
        else:
            lut = _luma_lut(0, int(round(65535.0 / white_scale)), 1.0, 0.0, 1.0, out_dtype.str)
            rgb = lut[rgb]
    if is_luma:
        if (rgb.shape[0], rgb.shape[1]) != (out_h, out_w) and not (half_scale and target_width is None):
            rgb = cv2.resize(rgb, (out_w, out_h), interpolation=cv2.INTER_AREA)
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY) if rgb.ndim == 3 else rgb
        gray = _convert_u8_u16(gray, out_dtype)
        _check_cancel(should_cancel)
        return gray
    if (rgb.shape[0], rgb.shape[1]) != (out_h, out_w):
        rgb = cv2.resize(rgb, (out_w, out_h), interpolation=cv2.INTER_AREA)
    rgb = _convert_u8_u16(rgb, out_dtype)
    if balance is not None:
        return rgb                  # already BGR
    if (rgb.ndim == 3 and rgb.shape[2] == 3 and rgb.dtype in (np.uint8, np.uint16)
            and rgb.flags.c_contiguous and rgb.flags.writeable):
        _exchange_red_blue(rgb)
        return rgb
    return rgb_to_bgr(rgb)


def decode_raw_luma_proxy(
    frame: Any, target_width: Optional[int], *, dtype: Any = np.uint8, should_cancel=None,
) -> Optional[np.ndarray]:
    """Decode a downscaled luminance proxy directly from an unaltered RAW ``SourceFrame``."""
    out_dtype = np.dtype(dtype)
    if out_dtype not in (np.dtype(np.uint8), np.dtype(np.uint16)):
        raise ValueError(f"Unsupported proxy luma dtype: {out_dtype}")
    return _decode_raw_proxy(frame, target_width, out_dtype, should_cancel, is_luma=True)


def decode_raw_rgb_proxy(
    frame: Any, target_width: Optional[int], *, dtype: Any = None, should_cancel=None,
) -> Optional[np.ndarray]:
    """Decode a downscaled BGR proxy directly from an unaltered RAW ``SourceFrame``."""
    source = unwrap_raw_proxy_source(frame)
    if source is None:
        return None
    out_dtype = np.dtype(source.dtype if dtype is None else dtype)
    if out_dtype not in (np.dtype(np.uint8), np.dtype(np.uint16)):
        raise ValueError(f"Unsupported proxy RGB dtype: {out_dtype}")
    return _decode_raw_proxy(frame, target_width, out_dtype, should_cancel, is_luma=False)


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
    return (direct_info, raw_page) if raw_page is not None else None


def _probe_linear_direct_header(path: str):
    details = _probe_linear_proxy_details(path)
    return details[0] if details is not None else None


def _probe_linear_proxy_details(path: str):
    if os.path.splitext(path)[1].lower() not in (".dng", ".tif", ".tiff"):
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
                raw_page, direct_info.height, direct_info.width,
                int(page_dtype.itemsize), needs_byteswap=needs_byteswap)
            return direct_info, bool(raw_page.is_memmappable), page_dtype, staging_bytes
    except (tifffile.TiffFileError, OSError, ValueError, KeyError, AttributeError, TypeError) as exc:
        logger.debug("LinearRaw header probe fell back for %s: %s", path, exc, exc_info=True)
        return None


def estimate_raw_proxy_decode_bytes(
    frame: Any, target_width: Optional[int], *, is_luma: bool = True,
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
                source, direct_info, page_is_memmappable, page_dtype, target_width,
                is_luma=is_luma, out_dtype=np.dtype(getattr(source, "dtype", np.uint16)),
                decode_staging_bytes=staging_bytes)
            return int(plan[-1])
    file_bytes = _safe_file_size(source.path)
    sensor_shape: tuple[int, ...] = tuple(getattr(source, "raw_sensor_shape", ()) or ())
    if len(sensor_shape) >= 2:
        sensor_h, sensor_w, cfa = int(sensor_shape[0]), int(sensor_shape[1]), True
    else:
        sensor_h, sensor_w, cfa = oriented_h, oriented_w, False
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
    out_bytes, file_bytes = frame_resolution_bytes(source, metadata_only=True), _safe_file_size(source.path)
    direct_info = _probe_linear_direct_header(source.path)
    if direct_info is not None and source.linear_metadata is not None:
        if direct_info.is_memmappable:
            return raw_decode_bytes(w, h, out_bytes, file_bytes, linear_direct=True)
        return direct_info.width * direct_info.height * max(1, direct_info.samplesperpixel) * 2 + out_bytes + file_bytes
    sensor_shape: tuple[int, ...] = tuple(getattr(source, "raw_sensor_shape", ()) or ())
    if len(sensor_shape) >= 2:
        return raw_decode_bytes(int(sensor_shape[0]), int(sensor_shape[1]), out_bytes, file_bytes, cfa=True)
    return raw_decode_bytes(w, h, out_bytes, file_bytes, cfa=False)
