"""Streaming Adobe PSD v1 / PSB v2 layered exporter with fast PackBits RLE compression."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import io
import os
import re
import struct
import tempfile
from typing import Callable, Iterable, Optional, Sequence, Tuple

import cv2
import numpy as np

from utils.file_modes import apply_destination_mode
from utils.image_utils import _serialize_export_exif, export_exif, to_display_uint8
from utils.layered_tiff import protect_sources, source_paths

_NATIVE_MODULE = None
_NATIVE_MODULE_RESOLVED = False


def _native_module():
    global _NATIVE_MODULE, _NATIVE_MODULE_RESOLVED
    if not _NATIVE_MODULE_RESOLVED:
        from core._native import load_native
        _NATIVE_MODULE = load_native()
        _NATIVE_MODULE_RESOLVED = True
    return _NATIVE_MODULE


def _native_packbits_encode():
    native = _native_module()
    return getattr(native, "of_io_packbits_encode", None) if native is not None else None


def _native_packbits_encode_rows():
    native = _native_module()
    return getattr(native, "of_io_packbits_encode_rows", None) if native is not None else None


def _native_psd_score():
    try:
        native = _native_module()
    except (ImportError, OSError, RuntimeError, AttributeError, ValueError, TypeError):
        return None
    return getattr(native, "of_io_psd_score_rows", None) if native is not None else None


def _native_psd_update():
    try:
        native = _native_module()
    except (ImportError, OSError, RuntimeError, AttributeError, ValueError, TypeError):
        return None
    return getattr(native, "of_io_psd_winner_update", None) if native is not None else None

PSD_SIGNATURE = b"8BPS"
PSD_VERSION, PSB_VERSION = 1, 2
PSD_MAX_DIMENSION, PSB_MAX_DIMENSION = 30000, 300000
PSD_COLOR_MODE_RGB = 3
PSD_COMPRESSION_RAW, PSD_COMPRESSION_RLE = 0, 1
PSD_RESOURCE_ICC_PROFILE = 0x040F
PSD_RESOURCE_EXIF = 1058
PSD_RESOURCE_XMP = 1060
_PSD_V1_MAX_U32, _DEFAULT_MASK_MAX_EDGE, _RLE_STRIP_ROWS = 0xFFFFFFFF, 1600, 256
_PSD_PREFETCH_MAX_PLANE_BYTES = 32 * 1024 * 1024
CHANNEL_USER_MASK, CHANNEL_ALPHA, CHANNEL_RED, CHANNEL_GREEN, CHANNEL_BLUE = -2, -1, 0, 1, 2
LAYER_FLAG_VISIBLE, LAYER_FLAG_HIDDEN = 0x00, 0x02
_MAX_RLE_WORKERS = max(1, min(8, os.cpu_count() or 4))
ProgressCallback = Callable[[int, int, str, str], None]

def _check_cancelled(cancelled) -> None:
    if cancelled is not None and cancelled():
        raise ValueError("Layered PSD export cancelled")

def _emit_progress(progress: Optional[ProgressCallback], current: int, total: int,
                   stage: str, detail: str = "") -> None:
    if progress is not None:
        progress(int(current), int(total), stage, detail)

def _packbits_encode_numpy(data: bytes | bytearray | memoryview | np.ndarray) -> bytes:
    """Vectorized NumPy Apple/Adobe PackBits RLE encoder for a single scanline."""
    arr = (np.ascontiguousarray(data, dtype=np.uint8).ravel()
           if isinstance(data, np.ndarray) else np.frombuffer(memoryview(data), dtype=np.uint8))
    if (n := arr.size) == 0:
        return b""
    if n == 1:
        return bytes((0, int(arr[0])))
    out, mv = bytearray(), memoryview(arr)

    def emit_literals(start: int, stop: int) -> None:
        for p in range(start, stop, 128):
            chunk = mv[p:min(stop, p + 128)]
            out.append(len(chunk) - 1)
            out.extend(chunk)

    def emit_run(val: int, count: int) -> bool:
        full, rem = divmod(count, 128)
        if full:
            out.extend(bytes((129, val)) * full)
        if rem >= 3:
            out.append((257 - rem) & 0xFF)
            out.append(val)
            return True
        return rem == 0

    diff = np.flatnonzero(arr[1:] != arr[:-1]) + 1
    if diff.size == 0:
        if not emit_run(int(arr[0]), n):
            rem = n % 128
            out.append(rem - 1)
            out.extend(bytes((int(arr[0]),)) * rem)
        return bytes(out)
    n_runs = diff.size + 1
    starts, ends = np.empty(n_runs, dtype=np.intp), np.empty(n_runs, dtype=np.intp)
    starts[0], starts[1:], ends[:-1], ends[-1] = 0, diff, diff, n
    if (run_pos := np.flatnonzero((ends - starts) >= 3)).size == 0:
        emit_literals(0, n)
        return bytes(out)
    lit_start = 0
    for idx in run_pos:
        rs, re = int(starts[idx]), int(ends[idx])
        if rs > lit_start:
            emit_literals(lit_start, rs)
        lit_start = re if emit_run(int(arr[rs]), re - rs) else re - (re - rs) % 128
    if lit_start < n:
        emit_literals(lit_start, n)
    return bytes(out)

def packbits_encode(data: bytes | bytearray | memoryview | np.ndarray) -> bytes:
    """Encode a single scanline using Apple/Adobe PackBits RLE (native C++17 when available)."""
    is_array = isinstance(data, np.ndarray)
    if is_array:
        if data.size == 0:
            return b""
        arr = np.ascontiguousarray(data, dtype=np.uint8).ravel()
        source = arr
    else:
        mv = memoryview(data)
        if len(mv) == 0:
            return b""
        arr = np.frombuffer(mv, dtype=np.uint8)
        source = mv
    if (native := _native_packbits_encode()) is not None:
        return bytes(native(arr))
    return _packbits_encode_numpy(source)

def packbits_decode(data: bytes | bytearray | memoryview, expected_length: Optional[int] = None) -> bytes:
    """Decode a PackBits RLE scanline (native C++17 when available, pure Python fallback)."""
    if expected_length is not None and expected_length >= 0:
        from core._native import load_native
        if (native_pb := getattr(load_native(), "of_io_packbits_decode", None)) is not None:
            dst = np.empty(int(expected_length), dtype=np.uint8)
            got = int(native_pb(np.frombuffer(data, dtype=np.uint8), dst))
            return dst[:got].tobytes()
    buf, n, out, i = memoryview(data), len(data), bytearray(), 0
    while i < n:
        header = buf[i]
        i += 1
        if header <= 127:
            count = header + 1
            out.extend(buf[i:i + count])
            i += count
        elif header >= 129 and i < n:
            out.extend(bytes((buf[i],)) * (257 - header))
            i += 1
    return bytes(out[:expected_length] if expected_length is not None else out)

def _encode_rle_strip(strip: np.ndarray, cancelled=None, *, count_dtype: str = ">u2") -> Tuple[bytes, bytes]:
    arr = (strip if isinstance(strip, np.ndarray) and strip.dtype == np.uint8 and strip.ndim == 2
           else np.ascontiguousarray(strip, dtype=np.uint8))
    h = arr.shape[0]
    if h == 0:
        return np.empty(0, dtype=count_dtype).tobytes(), b""
    if cancelled is not None and cancelled():
        raise ValueError("Layered PSD export cancelled")
    count_bytes = 2 if count_dtype == ">u2" else 4 if count_dtype == ">u4" else 0
    if count_bytes and (native_rows := _native_packbits_encode_rows()) is not None:
        counts, packed = native_rows(arr, count_bytes)
        return bytes(counts), bytes(packed)
    counts = np.empty(h, dtype=count_dtype)
    chunks: list[bytes] = []
    for y in range(h):
        if cancelled is not None and (y & 63) == 0 and cancelled():
            raise ValueError("Layered PSD export cancelled")
        encoded = packbits_encode(arr[y])
        counts[y] = len(encoded)
        chunks.append(encoded)
    return counts.tobytes(), b"".join(chunks)

def _submit_rle_plane(plane: np.ndarray, executor: Optional[ThreadPoolExecutor], cancelled,
                      count_dtype: str):
    """Start encoding one plane; return ready (counts, strips) or strip futures."""
    arr = (plane if isinstance(plane, np.ndarray) and plane.dtype == np.uint8 and plane.ndim == 2
           and _native_packbits_encode_rows() is not None
           else np.ascontiguousarray(plane, dtype=np.uint8))
    if (height := arr.shape[0]) == 0:
        return b"", ()
    if executor is None or height < _RLE_STRIP_ROWS * 2:
        counts, packed = _encode_rle_strip(arr, cancelled=cancelled, count_dtype=count_dtype)
        return counts, (packed,)
    return [executor.submit(_encode_rle_strip, arr[y:y + _RLE_STRIP_ROWS], cancelled, count_dtype=count_dtype)
            for y in range(0, height, _RLE_STRIP_ROWS)]


def _collect_rle_plane(pending, cancelled=None) -> Tuple[bytes, Tuple[bytes, ...]]:
    if isinstance(pending, tuple):
        return pending
    parts = []
    for fut in pending:
        _check_cancelled(cancelled)
        parts.append(fut.result())
    return b"".join(c for c, _ in parts), tuple(p for _, p in parts)


def _encode_rle_plane(plane: np.ndarray, *, executor: Optional[ThreadPoolExecutor] = None,
                      cancelled=None, count_dtype: str = ">u2") -> Tuple[bytes, Tuple[bytes, ...]]:
    """Encode one plane as RLE counts plus the ordered packed strips (never joined into one blob)."""
    return _collect_rle_plane(_submit_rle_plane(plane, executor, cancelled, count_dtype), cancelled)

def _to_color_uint8(image: np.ndarray, *, rgb: bool) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    disp = to_display_uint8(np.asarray(image))
    if disp.ndim == 2:
        plane = np.ascontiguousarray(disp, dtype=np.uint8)
        return np.broadcast_to(plane[..., None], (*plane.shape, 3)), None
    if disp.ndim == 3 and disp.shape[2] in (3, 4):
        if rgb:
            return disp[..., :3][..., ::-1], (disp[..., 3] if disp.shape[2] == 4 else None)
        color = disp if disp.shape[2] == 3 else disp[..., :3]
        alpha = np.ascontiguousarray(disp[..., 3], dtype=np.uint8) if disp.shape[2] == 4 else None
        return np.ascontiguousarray(color, dtype=np.uint8), alpha
    raise ValueError(f"Unsupported PSD image shape: {disp.shape}")

def _valid_mask_from_pixels(frame_arr: np.ndarray, *, cancelled=None) -> Optional[np.ndarray]:
    from core.render_context import _alignment_valid_mask
    return _alignment_valid_mask(frame_arr, should_cancel=cancelled)

def _display_work_bgr(disp: np.ndarray, cw: int, ch: int) -> np.ndarray:
    """Resize a display uint8 frame directly to the winner-map work size as contiguous BGR."""
    resize = disp.shape[:2] != (ch, cw)
    if disp.ndim == 2:
        return cv2.cvtColor(cv2.resize(disp, (cw, ch), interpolation=cv2.INTER_AREA) if resize else disp,
                            cv2.COLOR_GRAY2BGR)
    if disp.ndim == 3 and disp.shape[2] in (3, 4):
        if disp.shape[2] == 4:
            work = cv2.resize(disp, (cw, ch), interpolation=cv2.INTER_AREA) if resize else disp
            return cv2.cvtColor(work, cv2.COLOR_BGRA2BGR)
        if resize:
            return cv2.resize(disp, (cw, ch), interpolation=cv2.INTER_AREA)
        return disp if disp.flags.c_contiguous else np.ascontiguousarray(disp)
    raise ValueError(f"Unsupported PSD image shape: {disp.shape}")

def _frame_work_score(work_res_bgr, crop, valid, ox, oy, x1, y1, cw, ch):
    work_src = _display_work_bgr(to_display_uint8(np.asarray(crop)), cw, ch)
    lap = cv2.Laplacian(cv2.cvtColor(work_src, cv2.COLOR_BGR2GRAY), cv2.CV_32F, ksize=3)
    if (native_score := _native_psd_score()) is not None:
        score = np.empty((ch, cw), dtype=np.float32)
        native_score(work_src, work_res_bgr, lap, score)
    else:
        diff_u8 = cv2.absdiff(work_src, work_res_bgr)
        score = diff_u8[..., 0].astype(np.float32)
        score += diff_u8[..., 1]
        score += diff_u8[..., 2]
        score *= np.float32(1.0 / 3.0)
        np.abs(lap, out=lap)
        np.minimum(lap, np.float32(64.0), out=lap)
        lap *= np.float32(0.05)
        score -= lap
    if valid is not None:
        v_crop = np.asarray(valid[:y1 - oy, :x1 - ox], dtype=np.uint8)
        v_small = (cv2.resize(v_crop, (cw, ch), interpolation=cv2.INTER_NEAREST) if v_crop.shape != (ch, cw) else v_crop) > 0
        score[~v_small] = np.inf
    return score

def _compute_winner_map(
    result: np.ndarray, n_frames: int, *, frame_loader: Optional[Callable[[int], np.ndarray]] = None,
    depth_index: Optional[np.ndarray] = None, depth_reversed: bool = False,
    source_indices: Optional[np.ndarray] = None, valid_masks: Optional[Sequence[Optional[np.ndarray]]] = None,
    compute_valid_flags: Optional[Sequence[bool]] = None, offsets: Optional[Sequence[Tuple[int, int]]] = None,
    cancelled=None, progress: Optional[ProgressCallback] = None, progress_total: Optional[int] = None,
    max_work_edge: int = _DEFAULT_MASK_MAX_EDGE,
) -> np.ndarray:
    res_h, res_w = result.shape[:2]
    frame_offsets = list(offsets) if offsets is not None else [(0, 0)] * n_frames
    frame_valids = list(valid_masks) if valid_masks is not None else [None] * n_frames
    valid_flags = list(compute_valid_flags) if compute_valid_flags is not None else [False] * n_frames
    win_dtype = np.int16 if n_frames <= 32767 else np.int32
    if source_indices is not None and (idx := np.asarray(source_indices)).ndim == 2 and idx.shape == (res_h, res_w):
        winner_map = np.empty((res_h, res_w), dtype=win_dtype)
        for y in range(0, res_h, 512):
            _check_cancelled(cancelled)
            sl = slice(y, min(res_h, y + 512))
            winner_map[sl] = idx[sl].astype(np.int32) - 1
        return winner_map
    if depth_index is not None and (d := np.asarray(depth_index, dtype=np.float32)).ndim == 2:
        ox, oy = frame_offsets[0] if d.shape != (res_h, res_w) else (0, 0)
        winner_map = np.full((res_h, res_w), -1, dtype=win_dtype)
        dh, dw = min(d.shape[0], max(0, res_h - oy)), min(d.shape[1], max(0, res_w - ox))
        if dh > 0 and dw > 0:
            for y in range(0, dh, 512):
                _check_cancelled(cancelled)
                y_end = min(dh, y + 512)
                strip = d[y:y_end, :dw]
                finite, out_strip = np.isfinite(strip), winner_map[oy + y:oy + y_end, ox:ox + dw]
                if n_frames == 1:
                    out_strip[finite] = 0
                elif finite.any():
                    if finite.all():
                        vals = strip.astype(np.float64)
                        np.clip(vals, 0.0, 1.0, out=vals)
                        if depth_reversed:
                            np.subtract(1.0, vals, out=vals)
                        vals *= n_frames - 1
                        vals += 0.5
                        np.floor(vals, out=vals)
                        np.copyto(out_strip, vals, casting='unsafe')
                    else:
                        vals = np.clip(strip[finite].astype(np.float64), 0.0, 1.0)
                        out_strip[finite] = np.floor((1.0 - vals if depth_reversed else vals) * (n_frames - 1) + 0.5).astype(win_dtype)
        return winner_map
    if frame_loader is None:
        raise ValueError("frame_loader is required when neither depth_index nor source_indices is provided")
    long_edge = max(res_h, res_w)
    if max_work_edge > 0 and long_edge > max_work_edge:
        scale = float(max_work_edge) / float(long_edge)
        work_w, work_h = max(1, int(round(res_w * scale))), max(1, int(round(res_h * scale)))
        sx, sy = work_w / float(res_w), work_h / float(res_h)
    else:
        work_w, work_h, sx, sy = res_w, res_h, 1.0, 1.0
    work_res_bgr = _display_work_bgr(to_display_uint8(np.asarray(result)), work_w, work_h)
    best_score = np.full((work_h, work_w), np.inf, dtype=np.float32)
    work_winner = np.zeros((work_h, work_w), dtype=win_dtype)
    total_p = progress_total if progress_total is not None else max(1, n_frames)
    for i in range(n_frames):
        _check_cancelled(cancelled)
        _emit_progress(progress, i, total_p, "masks", f"{i + 1}/{n_frames}")
        frame, (ox, oy) = frame_loader(i), frame_offsets[i]
        x1, y1 = min(res_w, ox + frame.shape[1]), min(res_h, oy + frame.shape[0])
        wx0, wy0 = max(0, min(work_w, int(round(ox * sx)))), max(0, min(work_h, int(round(oy * sy))))
        wx1, wy1 = max(wx0, min(work_w, int(round(x1 * sx)))), max(wy0, min(work_h, int(round(y1 * sy))))
        cw, ch = wx1 - wx0, wy1 - wy0
        if ox < res_w and oy < res_h and x1 > ox and y1 > oy and cw > 0 and ch > 0:
            crop = frame[:y1 - oy, :x1 - ox]
            del frame
            valid = frame_valids[i]
            if valid is None and i < len(valid_flags) and valid_flags[i]:
                valid = _valid_mask_from_pixels(crop, cancelled=cancelled)
            score = _frame_work_score(work_res_bgr[wy0:wy1, wx0:wx1], crop, valid, ox, oy, x1, y1, cw, ch)
            del crop, valid
            region_best = best_score[wy0:wy1, wx0:wx1]
            region_winner = work_winner[wy0:wy1, wx0:wx1]
            if (native_update := _native_psd_update()) is not None:
                native_update(score, region_best, region_winner, i)
            else:
                better = score < region_best
                region_best[better] = score[better]
                region_winner[better] = i
        else:
            del frame
        _emit_progress(progress, i + 1, total_p, "masks", f"{i + 1}/{n_frames}")
    del best_score, work_res_bgr
    return (cv2.resize(work_winner, (res_w, res_h), interpolation=cv2.INTER_NEAREST).astype(win_dtype, copy=False)
            if (work_h, work_w) != (res_h, res_w) else work_winner)

def _feather_layer_mask(winner_map: np.ndarray, layer_idx: int, fh: int, fw: int,
                        ox: int, oy: int, valid: Optional[np.ndarray], sigma: float) -> np.ndarray:
    res_h, res_w = winner_map.shape[:2]
    x1, y1, mask = min(res_w, ox + fw), min(res_h, oy + fh), np.zeros((fh, fw), dtype=np.uint8)
    native = _native_module()
    build_mask = (getattr(native, "of_io_psd_build_layer_mask", None)
                  if native is not None else None)
    if (build_mask is not None and ox >= 0 and oy >= 0
            and winner_map.dtype in (np.uint8, np.uint16, np.int16, np.int32)):
        build_mask(winner_map, int(layer_idx), int(ox), int(oy), mask)
    elif ox < res_w and oy < res_h and x1 > ox and y1 > oy:
        roi_w, roi_h, win_roi = x1 - ox, y1 - oy, winner_map[oy:y1, ox:x1]
        if win_roi.dtype == np.int16:
            if ox == 0 and oy == 0 and roi_h == fh and roi_w == fw:
                cv2.compare(win_roi, int(layer_idx), cv2.CMP_EQ, dst=mask)
            else:
                mask[:roi_h, :roi_w] = cv2.compare(win_roi, int(layer_idx), cv2.CMP_EQ)
        else:
            mask[:roi_h, :roi_w] = np.where(win_roi == layer_idx, np.uint8(255), np.uint8(0))
    if sigma > 0.0 and fh > 1 and fw > 1:
        ksize = min(max(3, int(round(sigma * 3.0)) * 2 + 1), 31)
        cv2.GaussianBlur(mask, (ksize, ksize), sigmaX=sigma, sigmaY=sigma, dst=mask, borderType=cv2.BORDER_REPLICATE)
    if valid is not None and (v_arr := np.asarray(valid, dtype=bool)).shape == (fh, fw):
        mask[~v_arr] = 0
    return mask

def compute_source_contribution_masks(
    result: np.ndarray, source_frames: Sequence[np.ndarray], *, depth_index: Optional[np.ndarray] = None,
    source_indices: Optional[np.ndarray] = None, valid_masks: Optional[Sequence[Optional[np.ndarray]]] = None,
    offsets: Optional[Sequence[Tuple[int, int]]] = None, feather_sigma: float = 2.0, cancelled=None,
) -> list[np.ndarray]:
    """Compute per-source soft-feathered uint8 contribution masks (0..255)."""
    if not (n_frames := len(source_frames)):
        return []
    frame_offsets = list(offsets) if offsets is not None else [(0, 0)] * n_frames
    frame_valids = list(valid_masks) if valid_masks is not None else [None] * n_frames
    winner_map = _compute_winner_map(
        result, n_frames, frame_loader=lambda i: source_frames[i], depth_index=depth_index,
        source_indices=source_indices, valid_masks=frame_valids, offsets=frame_offsets, cancelled=cancelled)
    sigma, masks = max(0.0, float(feather_sigma)), []
    for i, frame in enumerate(source_frames):
        _check_cancelled(cancelled)
        ox, oy = frame_offsets[i]
        masks.append(_feather_layer_mask(winner_map, i, frame.shape[0], frame.shape[1],
                                         ox, oy, frame_valids[i], sigma))
    return masks

@dataclass
class PsdLayerSpec:
    """One 8-bit RGB/RGBA layer to encode into a PSD v1 document."""

    name: str
    rgb: np.ndarray
    offset_x: int = 0
    offset_y: int = 0
    visible: bool = True
    opacity: int = 255
    alpha: Optional[np.ndarray] = None
    user_mask: Optional[np.ndarray] = None

@dataclass
class _StreamingLayerMeta:
    name: str
    height: int
    width: int
    offset_x: int
    offset_y: int
    visible: bool
    opacity: int
    channel_ids: Tuple[int, ...]
    has_user_mask: bool
    provide_planes: Callable[[], Sequence[np.ndarray]]

def _rgb_planes(rgb: np.ndarray, alpha: Optional[np.ndarray] = None,
                mask: Optional[np.ndarray] = None) -> Tuple[np.ndarray, ...]:
    return tuple(([alpha] if alpha is not None else []) + [rgb[..., 0], rgb[..., 1], rgb[..., 2]]
                 + ([mask] if mask is not None else []))

def _pascal_string_padded(name: str, multiple: int = 4) -> bytes:
    encoded = name.encode("ascii", errors="replace")[:255]
    raw = bytes((len(encoded),)) + encoded
    return raw + b"\x00" * ((-len(raw)) % multiple)

def _unicode_layer_name_block(name: str) -> bytes:
    utf16 = name.encode("utf-16-be")
    payload = struct.pack(">I", len(utf16) // 2) + utf16
    return b"8BIMluni" + struct.pack(">I", len(payload) + ((-len(payload)) % 4)) + payload + b"\x00" * ((-len(payload)) % 4)

def _image_resource_block(resource_id: int, data: bytes) -> bytes:
    return (b"8BIM" + struct.pack(">H2sI", resource_id, b"\x00\x00", len(data))
            + data + (b"\x00" if len(data) % 2 else b""))


def _xmp_datetime(value) -> str:
    if not value:
        return ""
    from datetime import datetime

    try:
        return datetime.strptime(str(value).strip(), "%Y:%m:%d %H:%M:%S").isoformat()
    except ValueError:
        return ""


def _xmp_rational(value) -> str:
    if value is None:
        return ""
    from fractions import Fraction

    try:
        if isinstance(value, tuple) and len(value) == 2:
            fraction = Fraction(int(value[0]), int(value[1]))
        else:
            fraction = Fraction(value)
    except (OverflowError, TypeError, ValueError, ZeroDivisionError):
        return ""
    return f"{fraction.numerator}/{fraction.denominator}"


def _xmp_gps(values, ref) -> str:
    try:
        degrees, minutes, seconds = (float(v) for v in values)
    except (TypeError, ValueError, OverflowError):
        return ""
    if ref not in ("N", "S", "E", "W") or not (0 <= degrees <= 180 and 0 <= minutes < 60 and 0 <= seconds < 60):
        return ""
    decimal_minutes = f"{minutes + seconds / 60:.10f}".rstrip("0").rstrip(".")
    return f"{int(degrees)},{decimal_minutes}{ref}"


def _build_xmp_packet(meta) -> bytes:
    """XMP packet mirroring the sanitized EXIF subset carried by PSD exports."""
    from xml.etree.ElementTree import Element, SubElement, tostring

    exif_ifd = meta.get(0x8769, {})
    gps_ifd = meta.get(0x8825, {})
    description = Element("rdf:Description")

    def text(value):
        if value is None:
            return ""
        return re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\ud800-\udfff\ufffe\uffff]", "", str(value))

    def add(name, value):
        if clean := text(value):
            description.set(name, clean)

    def add_array(name, container, values):
        items = [clean for value in values if (clean := text(value))]
        if items:
            array = SubElement(SubElement(description, name), f"rdf:{container}")
            attributes = {"xml:lang": "x-default"} if container == "Alt" else {}
            for item in items:
                SubElement(array, "rdf:li", attributes).text = item

    add("tiff:Make", meta.get(271))
    add("tiff:Model", meta.get(272))
    add("xmp:ModifyDate", _xmp_datetime(meta.get(306)))
    add_array("dc:creator", "Seq", (meta.get(315),))
    add_array("dc:description", "Alt", (meta.get(270),))
    add_array("dc:rights", "Alt", (meta.get(33432),))
    add("exif:ExposureProgram", exif_ifd.get(34850))
    add("exif:ExposureTime", _xmp_rational(exif_ifd.get(33434)))
    add("exif:FNumber", _xmp_rational(exif_ifd.get(33437)))
    iso = exif_ifd.get(34855)
    add_array("exif:ISOSpeedRatings", "Seq", iso if isinstance(iso, tuple) else (iso,))
    add("exif:DateTimeOriginal", _xmp_datetime(exif_ifd.get(36867)))
    digitized = _xmp_datetime(exif_ifd.get(36868))
    add("exif:DateTimeDigitized", digitized)
    add("xmp:CreateDate", digitized)
    add("exif:FocalLength", _xmp_rational(exif_ifd.get(37386)))
    add("exifEX:LensModel", exif_ifd.get(42036))
    add("exif:FocalLengthIn35mmFilm", exif_ifd.get(41989))
    if 2 in gps_ifd and 1 in gps_ifd:
        add("exif:GPSLatitude", _xmp_gps(gps_ifd[2], gps_ifd[1]))
    if 4 in gps_ifd and 3 in gps_ifd:
        add("exif:GPSLongitude", _xmp_gps(gps_ifd[4], gps_ifd[3]))
    if altitude := _xmp_rational(gps_ifd.get(6)):
        add("exif:GPSAltitude", altitude)
        reference = gps_ifd.get(5)
        if isinstance(reference, bytes) and len(reference) == 1:
            reference = reference[0]
        if reference in (0, 1):
            add("exif:GPSAltitudeRef", reference)
    if not (description.attrib or len(description)):
        return b""
    description.set("rdf:about", "")
    root = Element("x:xmpmeta", {"xmlns:x": "adobe:ns:meta/"})
    rdf = SubElement(root, "rdf:RDF", {
        "xmlns:rdf": "http://www.w3.org/1999/02/22-rdf-syntax-ns#",
        "xmlns:tiff": "http://ns.adobe.com/tiff/1.0/",
        "xmlns:exif": "http://ns.adobe.com/exif/1.0/",
        "xmlns:exifEX": "http://cipa.jp/exif/1.0/",
        "xmlns:dc": "http://purl.org/dc/elements/1.1/",
        "xmlns:xmp": "http://ns.adobe.com/xap/1.0/",
    })
    rdf.append(description)
    return (b'<?xpacket begin="\xef\xbb\xbf" id="W5M0MpCehiHzreSzNTczkc9d"?>'
            + tostring(root, encoding="utf-8") + b'<?xpacket end="w"?>')


def _build_image_resources(icc_profile: bytes, exif: bytes = b"") -> bytes:
    blocks = []
    if icc_profile:
        blocks.append(_image_resource_block(PSD_RESOURCE_ICC_PROFILE, icc_profile))
    meta = export_exif(exif) if exif else None
    if encoded_exif := _serialize_export_exif(meta):
        blocks.append(_image_resource_block(PSD_RESOURCE_EXIF, encoded_exif[6:]))
        packet = _build_xmp_packet(meta)
        if packet:
            blocks.append(_image_resource_block(PSD_RESOURCE_XMP, packet))
    return b"".join(blocks)

def _finish_section(stream, start_pos: int, large_format: bool) -> Tuple[int, int]:
    end_pos = stream.tell()
    if (end_pos - start_pos) % 2:
        stream.write(b"\x00")
        end_pos += 1
    length = end_pos - start_pos
    if not large_format and length > _PSD_V1_MAX_U32:
        raise ValueError("Layered PSD v1 exceeds 4 GiB limit; please save with the .psb extension")
    return length, end_pos

def _write_psd_stream(
    stream, comp_rgb: np.ndarray, comp_alpha: Optional[np.ndarray],
    layer_metas: Sequence[_StreamingLayerMeta], *, icc_profile: bytes = b"", exif: bytes = b"",
    cancelled=None, progress: Optional[ProgressCallback] = None,
    progress_offset: int = 0, progress_total: Optional[int] = None, large_format: bool = False,
    prefetch_planes: bool = True,
) -> None:
    _check_cancelled(cancelled)
    height, width = comp_rgb.shape[:2]
    max_dim = PSB_MAX_DIMENSION if large_format else PSD_MAX_DIMENSION
    if height <= 0 or width <= 0:
        raise ValueError("PSD export requires a non-empty image")
    if height > max_dim or width > max_dim:
        raise ValueError(f"{'PSB v2' if large_format else 'PSD v1'} supports dimensions up to "
                         f"{max_dim}x{max_dim} (got {width}x{height})")
    version, (len_fmt, len_size), (count_dtype, count_bytes_per_row) = (
        (PSB_VERSION if large_format else PSD_VERSION),
        ((">Q", 8) if large_format else (">I", 4)), ((">u4", 4) if large_format else (">u2", 2)))
    n_layers = len(layer_metas)
    total_steps = progress_total if progress_total is not None else (progress_offset + n_layers + 1)
    resources = _build_image_resources(icc_profile or b"", exif or b"")
    stream.write(struct.pack(">4sH6sHIIHHII", PSD_SIGNATURE, version, b"\x00" * 6,
                             4 if comp_alpha is not None else 3, height, width, 8, PSD_COLOR_MODE_RGB,
                             0, len(resources)) + resources)
    layer_mask_len_pos = stream.tell()
    stream.write(b"\x00" * len_size)
    layer_mask_start, layer_info_len_pos = stream.tell(), stream.tell()
    stream.write(b"\x00" * len_size)
    layer_info_start = stream.tell()
    stream.write(struct.pack(">h", n_layers))
    channel_len_positions: list[list[int]] = []
    for meta in layer_metas:
        _check_cancelled(cancelled)
        top, left = int(meta.offset_y), int(meta.offset_x)
        bottom, right = top + int(meta.height), left + int(meta.width)
        stream.write(struct.pack(">iiiiH", top, left, bottom, right, len(meta.channel_ids)))
        ch_positions: list[int] = []
        for ch_id in meta.channel_ids:
            stream.write(struct.pack(">h", ch_id))
            ch_positions.append(stream.tell())
            stream.write(b"\x00" * len_size)
        channel_len_positions.append(ch_positions)
        flags = LAYER_FLAG_VISIBLE if meta.visible else LAYER_FLAG_HIDDEN
        stream.write(b"8BIMnorm" + struct.pack(">BBBB", max(0, min(255, int(meta.opacity))), 0, flags, 0))
        extra = bytearray(struct.pack(">IiiiiBBH", 20, top, left, bottom, right, 0, 0, 0)
                          if meta.has_user_mask else struct.pack(">I", 0))
        extra.extend(struct.pack(">I", 0) + _pascal_string_padded(meta.name, 4) + _unicode_layer_name_block(meta.name))
        stream.write(struct.pack(">I", len(extra)) + extra)
    rle_header, encoded_lengths = struct.pack(">H", PSD_COMPRESSION_RLE), []
    with ThreadPoolExecutor(max_workers=_MAX_RLE_WORKERS) as executor:
        for layer_idx, meta in enumerate(layer_metas):
            _check_cancelled(cancelled)
            _emit_progress(progress, progress_offset + layer_idx + 1, total_steps, "layer", meta.name)
            planes = meta.provide_planes()
            if len(planes) != len(meta.channel_ids):
                raise ValueError(f"Layer {meta.name!r} plane count mismatch: "
                                 f"expected {len(meta.channel_ids)}, got {len(planes)}")
            layer_ch_lens: list[int] = []
            pending = None
            for plane_idx, plane in enumerate(planes):
                _check_cancelled(cancelled)
                if pending is None:
                    pending = _submit_rle_plane(plane, executor, cancelled, count_dtype)
                next_pending = None
                if prefetch_planes and plane_idx + 1 < len(planes):
                    next_plane = planes[plane_idx + 1]
                    if (getattr(next_plane, "nbytes", 0) <= _PSD_PREFETCH_MAX_PLANE_BYTES
                            and next_plane.shape[0] >= _RLE_STRIP_ROWS * 2):
                        next_pending = _submit_rle_plane(next_plane, executor, cancelled, count_dtype)
                counts, strips = _collect_rle_plane(pending, cancelled)
                ch_len = 2 + len(counts) + sum(map(len, strips))
                if not large_format and ch_len > _PSD_V1_MAX_U32:
                    raise ValueError("Layered PSD v1 exceeds 4 GiB limit; please save with the .psb extension")
                stream.write(rle_header)
                stream.write(counts)
                for strip in strips:
                    stream.write(strip)
                layer_ch_lens.append(ch_len)
                del counts, strips
                pending = next_pending
            encoded_lengths.append(layer_ch_lens)
            del planes
        layer_info_len, _ = _finish_section(stream, layer_info_start, large_format)
        stream.write(struct.pack(">I", 0))
        layer_mask_len, layer_mask_end = _finish_section(stream, layer_mask_start, large_format)
        for pos, val in ((layer_mask_len_pos, layer_mask_len), (layer_info_len_pos, layer_info_len)):
            stream.seek(pos)
            stream.write(struct.pack(len_fmt, val))
        for ch_positions, ch_lens in zip(channel_len_positions, encoded_lengths):
            for pos, ch_len in zip(ch_positions, ch_lens):
                stream.seek(pos)
                stream.write(struct.pack(len_fmt, ch_len))
        stream.seek(layer_mask_end)
        _check_cancelled(cancelled)
        _emit_progress(progress, total_steps, total_steps, "composite", "")
        comp_planes = _rgb_planes(comp_rgb, comp_alpha)
        stream.write(rle_header)
        comp_counts_pos = stream.tell()
        stream.write(b"\x00" * (len(comp_planes) * height * count_bytes_per_row))
        all_comp_counts = bytearray()
        pending = None
        for plane_idx, plane in enumerate(comp_planes):
            _check_cancelled(cancelled)
            if pending is None:
                pending = _submit_rle_plane(plane, executor, cancelled, count_dtype)
            next_pending = None
            if prefetch_planes and plane_idx + 1 < len(comp_planes):
                next_plane = comp_planes[plane_idx + 1]
                if (getattr(next_plane, "nbytes", 0) <= _PSD_PREFETCH_MAX_PLANE_BYTES
                        and next_plane.shape[0] >= _RLE_STRIP_ROWS * 2):
                    next_pending = _submit_rle_plane(next_plane, executor, cancelled, count_dtype)
            counts, strips = _collect_rle_plane(pending, cancelled)
            all_comp_counts.extend(counts)
            for strip in strips:
                stream.write(strip)
            del counts, strips
            pending = next_pending
        comp_end = stream.tell()
        stream.seek(comp_counts_pos)
        stream.write(all_comp_counts)
        stream.seek(comp_end)

def write_psd_bytes(composite: np.ndarray, layers: Sequence[PsdLayerSpec], *, icc_profile: bytes = b"", exif: bytes = b"",
                    cancelled=None, progress: Optional[ProgressCallback] = None) -> bytes:
    """Serialize an Adobe PSD v1 document into bytes."""
    _check_cancelled(cancelled)
    comp_rgb, comp_alpha = _to_color_uint8(composite, rgb=True)
    metas = [_StreamingLayerMeta(
        name=spec.name, height=spec.rgb.shape[0], width=spec.rgb.shape[1],
        offset_x=int(spec.offset_x), offset_y=int(spec.offset_y),
        visible=bool(spec.visible), opacity=int(spec.opacity),
        channel_ids=tuple(([CHANNEL_ALPHA] if spec.alpha is not None else [])
                          + [CHANNEL_RED, CHANNEL_GREEN, CHANNEL_BLUE]
                          + ([CHANNEL_USER_MASK] if spec.user_mask is not None else [])),
        has_user_mask=spec.user_mask is not None,
        provide_planes=lambda s=spec: _rgb_planes(s.rgb, s.alpha, s.user_mask),
    ) for spec in layers]
    buf = io.BytesIO()
    _write_psd_stream(buf, comp_rgb, comp_alpha, metas, icc_profile=icc_profile or b"", exif=exif or b"",
                      cancelled=cancelled, progress=progress)
    return buf.getvalue()

def _layer_name(frame, index: int) -> str:
    raw_name = getattr(frame, "name", "") or ""
    base = os.path.basename(str(raw_name)) if raw_name else f"Source {index}"
    page = getattr(frame, "page", None)
    return (f"{base} ({page + 1})" if page is not None else base)[:120]

def _frame_shape_and_alpha(frame_obj) -> Tuple[int, int, bool]:
    shape = getattr(frame_obj, "shape", None) or np.asarray(frame_obj).shape
    return int(shape[0]), int(shape[1]), len(shape) == 3 and int(shape[2]) == 4

def _collect_psd_sources(context, ctx_frames, source_frames, source_names, depth_index, cancelled):
    names, offsets, shapes, has_valid_flags, depth_reversed = [], [], [], [], False
    if ctx_frames:
        from core.source_frames import resolve_frame
        for idx, frame in enumerate(ctx_frames, 1):
            _check_cancelled(cancelled)
            names.append(_layer_name(frame, idx))
            offsets.append((int(getattr(frame, "offset_x", 0)), int(getattr(frame, "offset_y", 0))))
            shapes.append(_frame_shape_and_alpha(frame.image))
            has_valid_flags.append(bool(getattr(frame, "aligned", False)))
        rd = getattr(context, "rendered_depth", None)
        if depth_index is None and rd is not None:
            depth_index = rd.get("index") if isinstance(rd, dict) else getattr(rd, "index", None)
            depth_reversed = bool(rd.get("reverse_order", False) if isinstance(rd, dict)
                                  else getattr(rd, "reverse_order", False))
        loader = lambda i: np.asarray(resolve_frame(ctx_frames[i].image, should_cancel=cancelled))
        return len(ctx_frames), names, offsets, shapes, has_valid_flags, depth_index, depth_reversed, loader
    if source_frames:
        for idx, frame in enumerate(source_frames, 1):
            _check_cancelled(cancelled)
            name = (str(source_names[idx - 1])
                    if source_names and idx - 1 < len(source_names) and source_names[idx - 1]
                    else f"Source {idx}")
            names.append(os.path.basename(name) or f"Source {idx}")
            offsets.append((0, 0))
            shapes.append(_frame_shape_and_alpha(frame))
            has_valid_flags.append(False)
        return len(source_frames), names, offsets, shapes, has_valid_flags, depth_index, False, lambda i: np.asarray(source_frames[i])
    return 0, names, offsets, shapes, has_valid_flags, depth_index, False, lambda i: (_ for _ in ()).throw(IndexError(i))

def export_layered_psd(
    path: str, result: np.ndarray, context=None, *, source_frames: Optional[Sequence[np.ndarray]] = None,
    source_names: Optional[Sequence[str]] = None, depth_index: Optional[np.ndarray] = None,
    source_indices: Optional[np.ndarray] = None, icc_profile: bytes = b"", feather_sigma: float = 2.0,
    mask_mode: str = "layer_mask", cancelled=None, progress: Optional[ProgressCallback] = None,
    protected_sources: Iterable[str] = (), prepare_result: Optional[Callable[[np.ndarray], np.ndarray]] = None,
    exif: bytes = b"",
) -> str:
    """Write a layered Adobe PSD v1 / PSB v2 file atomically via low-RAM disk streaming."""
    destination = os.path.abspath(os.fspath(path))
    if (ext := os.path.splitext(destination)[1].lower()) not in (".psd", ".psb"):
        raise ValueError("Layered PSD export requires a .psd or .psb filename")
    large_format = ext == ".psb"
    ctx_frames = tuple(getattr(context, "frames", ()) or ()) if context is not None else ()
    sources_to_protect = source_paths(
        protected_sources, getattr(context, "source_paths", ()) if context is not None else (),
        (name for frame in ctx_frames if (name := getattr(frame, "name", None)) and os.path.isabs(name)),
    )
    protect_sources((destination,), sources_to_protect)
    _check_cancelled(cancelled)
    n_sources, names, offsets, shapes, has_valid_flags, depth_index, depth_reversed, frame_loader = _collect_psd_sources(
        context, ctx_frames, source_frames, source_names, depth_index, cancelled)
    has_mask_stage = n_sources > 0
    uses_fallback_masks = has_mask_stage and depth_index is None and source_indices is None
    mask_steps = n_sources if uses_fallback_masks else (1 if has_mask_stage else 0)
    total_steps = mask_steps + n_sources + 2
    winner_map: Optional[np.ndarray] = None
    if has_mask_stage:
        if not uses_fallback_masks:
            _emit_progress(progress, 0, total_steps, "masks", "")
        winner_map = _compute_winner_map(
            result, n_sources, frame_loader=frame_loader, depth_index=depth_index,
            depth_reversed=depth_reversed, source_indices=source_indices, compute_valid_flags=has_valid_flags,
            offsets=offsets, cancelled=cancelled, progress=progress if uses_fallback_masks else None,
            progress_total=total_steps)
        if not uses_fallback_masks:
            _emit_progress(progress, 1, total_steps, "masks", "")
    _check_cancelled(cancelled)
    res_rgb, res_alpha = _to_color_uint8(prepare_result(result) if prepare_result else result, rgb=True)
    sigma = max(0.0, float(feather_sigma))
    streaming_metas: list[_StreamingLayerMeta] = []
    for i in range(n_sources):
        fh, fw, has_src_alpha = shapes[i]
        ox, oy = offsets[i]
        has_valid, expect_alpha = has_valid_flags[i], has_src_alpha or has_valid_flags[i]
        alpha_mode = mask_mode == "alpha"
        ch_ids = tuple(([CHANNEL_ALPHA] if (alpha_mode or expect_alpha) else [])
                       + [CHANNEL_RED, CHANNEL_GREEN, CHANNEL_BLUE]
                       + ([] if alpha_mode else [CHANNEL_USER_MASK]))

        def _make_provider(idx=i, lh=fh, lw=fw, ox_=ox, oy_=oy, exp_a=expect_alpha, chk_v=has_valid):
            def _provide() -> Sequence[np.ndarray]:
                _check_cancelled(cancelled)
                frame_arr = frame_loader(idx)
                valid = _valid_mask_from_pixels(frame_arr, cancelled=cancelled) if chk_v else None
                contrib_mask = _feather_layer_mask(winner_map, idx, lh, lw, ox_, oy_, valid, sigma)
                src_rgb, valid_alpha = _to_color_uint8(frame_arr, rgb=True)
                del frame_arr
                if valid is not None:
                    v_u8 = np.where(np.asarray(valid, dtype=bool), np.uint8(255), np.uint8(0))
                    valid_alpha = np.minimum(valid_alpha, v_u8) if valid_alpha is not None else v_u8
                if alpha_mode:
                    if valid_alpha is not None:
                        np.minimum(contrib_mask, valid_alpha, out=contrib_mask)
                    return _rgb_planes(src_rgb, contrib_mask)
                alpha_plane = (valid_alpha if valid_alpha is not None else np.full((lh, lw), 255, dtype=np.uint8)) if exp_a else None
                return _rgb_planes(src_rgb, alpha_plane, contrib_mask)
            return _provide

        streaming_metas.append(_StreamingLayerMeta(
            name=names[i], height=fh, width=fw, offset_x=ox, offset_y=oy, visible=False, opacity=255,
            channel_ids=ch_ids, has_user_mask=not alpha_mode, provide_planes=_make_provider(),
        ))
    merged_ch_ids = ((CHANNEL_ALPHA, CHANNEL_RED, CHANNEL_GREEN, CHANNEL_BLUE)
                     if res_alpha is not None else (CHANNEL_RED, CHANNEL_GREEN, CHANNEL_BLUE))
    streaming_metas.append(_StreamingLayerMeta(
        name="Merged Result", height=res_rgb.shape[0], width=res_rgb.shape[1], offset_x=0, offset_y=0,
        visible=True, opacity=255, channel_ids=merged_ch_ids, has_user_mask=False,
        provide_planes=lambda: _rgb_planes(res_rgb, res_alpha),
    ))
    temporary, parent_dir = None, os.path.dirname(destination) or "."
    os.makedirs(parent_dir, exist_ok=True)
    try:
        with tempfile.NamedTemporaryFile(mode="wb+", prefix=".layered-", suffix=ext,
                                         dir=parent_dir, delete=False, buffering=1024 * 1024) as stream:
            temporary = stream.name
            _write_psd_stream(stream, res_rgb, res_alpha, streaming_metas, icc_profile=icc_profile or b"",
                              exif=exif or b"",
                              cancelled=cancelled, progress=progress, progress_offset=mask_steps,
                              progress_total=total_steps, large_format=large_format)
            stream.flush()
            os.fsync(stream.fileno())
        _check_cancelled(cancelled)
        protect_sources((destination,), sources_to_protect)
        apply_destination_mode(temporary, destination)
        os.replace(temporary, destination)
        temporary = None
        return destination
    finally:
        if temporary and os.path.exists(temporary):
            try:
                os.unlink(temporary)
            except OSError:
                pass
