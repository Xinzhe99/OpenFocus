"""Products derived from normalized focus positions."""
import numpy as np

from core.depth_map import DepthMapCancelled

_ROWS = 128

def _cancel(should_cancel):
    if should_cancel is not None and should_cancel():
        raise DepthMapCancelled()

def _rendered_depth_pixels(depth, shape, origin, *, colorized, should_cancel):
    from core.frame_storage import create_transient_frame, frame_region
    from utils.colormap import colorize

    index, (x, y), (left, top, width, height) = depth.index, origin, depth.valid_rect
    rows = min(_ROWS, max(1, (1 << 20) // shape[1]))
    if (not colorized and origin == (0, 0) and index.shape == shape
            and depth.valid_rect == (0, 0, shape[1], shape[0]) and depth.valid_mask is None):
        for start in range(0, shape[0], rows):
            _cancel(should_cancel)
            with frame_region(index, np.s_[start:start + rows]) as strip:
                if not np.isfinite(strip).all():
                    break
        else:
            return index
    pixels = create_transient_frame((*shape, 3), np.uint8) if colorized else create_transient_frame(shape, np.float32)
    invalid = 0 if colorized else np.nan
    for start in range(0, shape[0], rows):
        _cancel(should_cancel)
        stop = min(start + rows, shape[0])
        with frame_region(pixels, np.s_[start:stop], write=True, writeback=True) as target:
            target.fill(invalid)
            first, last = max(start - y, top), min(stop - y, top + height)
            if first >= last or not width:
                continue
            region, dest = np.s_[first:last, left:left + width], target[y + first - start:y + last - start, x + left:x + left + width]
            with frame_region(index, region) as values, frame_region(depth.valid_mask, region) as mask:
                valid = np.isfinite(values) if mask is None else np.logical_and(np.isfinite(values), mask)
                np.copyto(dest, colorize(values, 'turbo', invert=False, gamma=1.0) if colorized else values,
                          where=valid[..., None] if colorized else valid)
    return pixels

def _rendered_depth_metadata(context, depth, origin):
    step = -1 if depth.reverse_order else 1
    return {
        'description': 'Normalized focus positions 0..1 (first to last in processing order).',
        'method': context.algorithm, 'parameters': depth.parameters,
        'source_indices': [int(index) for index in context.source_indices[::step]],
        'frame_names': [frame.name for frame in context.frames[::step]],
        'roi_mode': context.roi_mode, 'roi_rect': context.roi_rect,
        'mapping': {
            'frame_count': len(context.frames),
            'frame_position': 'value * (frame_count - 1), zero-based in processing order',
            'source_index_base': 0, 'reverse_order': depth.reverse_order, 'invalid': 'NaN',
            'output_size_wh': [context.width, context.height],
            'focus_map_size_wh': [depth.index.shape[1], depth.index.shape[0]],
            'focus_map_offset_xy': origin, 'valid_rect_xywh': depth.valid_rect,
        },
    }

def export_rendered_depth(path, context, *, colorized: bool, should_cancel=None) -> bool:
    """Export the completed result's stored focus positions in output coordinates."""
    import os
    from core.registration import RegistrationCancelled
    from utils.image_utils import imwrite_auto, imwrite_float_tiff

    _cancel(should_cancel)
    depth, ext = context.rendered_depth, os.path.splitext(os.fspath(path))[1].lower()
    if depth is None or ext not in (('.png',) if colorized else ('.tif', '.tiff')):
        return False
    index = depth.index
    if index.ndim != 2 or not index.size or index.dtype != np.float32:
        return False
    if depth.valid_mask is not None and depth.valid_mask.shape != index.shape:
        return False
    shape, origin = (context.height, context.width), (0, 0)
    if context.roi_mode == 'paste':
        if not context.frames:
            return False
        origin = context.frames[0].offset_x, context.frames[0].offset_y
    elif index.shape != shape:
        return False
    x, y = origin
    left, top, width, height = depth.valid_rect
    if (min(x, y, left, top, width, height) < 0 or y + index.shape[0] > shape[0]
            or x + index.shape[1] > shape[1] or top + height > index.shape[0] or left + width > index.shape[1]):
        return False
    pixels = _rendered_depth_pixels(depth, shape, origin, colorized=colorized, should_cancel=should_cancel)
    _cancel(should_cancel)
    try:
        return (imwrite_auto(path, pixels, strip_exif=True, should_cancel=should_cancel) if colorized
                else imwrite_float_tiff(path, pixels, _rendered_depth_metadata(context, depth, origin), should_cancel=should_cancel))
    except RegistrationCancelled as exc:
        raise DepthMapCancelled() from exc

def _native_estimate_indices():
    try:
        from core._native import load_native
        mod = load_native()
        return None if mod is None else getattr(mod, "of_depth_estimate_indices", None)
    except (ImportError, OSError, RuntimeError, AttributeError, ValueError, TypeError):
        return None


def _native_render_indices():
    try:
        from core._native import load_native
        mod = load_native()
        return None if mod is None else getattr(mod, "of_depth_render_indices", None)
    except (ImportError, OSError, RuntimeError, AttributeError, ValueError, TypeError):
        return None


def estimate_indices(index, count, valid_mask=None, should_cancel=None):
    """Quantize normalized positions to 1-based uint16 indices; 0 is invalid."""
    if not (2 <= count <= 65535):
        raise ValueError("Source-index export requires 2 to 65535 frames")
    if (index := np.asarray(index)).ndim != 2:
        raise ValueError("Focus positions must be a two-dimensional map")
    if valid_mask is not None and (valid_mask := np.asarray(valid_mask, dtype=bool)).shape != index.shape:
        raise ValueError("Validity mask does not match focus positions")
    if index.dtype == np.float32 and (native_fn := _native_estimate_indices()) is not None:
        result = np.empty(index.shape, dtype=np.uint16)
        ok = True
        if should_cancel is None:
            idx_c = np.ascontiguousarray(index)
            mask_c = None if valid_mask is None else np.ascontiguousarray(valid_mask)
            try:
                ok = native_fn(idx_c, result, int(count), mask_c, 0) == 0
            except (ImportError, OSError, RuntimeError, AttributeError, ValueError, TypeError):
                ok = False
        else:
            for y in range(0, index.shape[0], _ROWS):
                _cancel(should_cancel)
                idx_c = np.ascontiguousarray(index[y:y + _ROWS])
                mask_c = None if valid_mask is None else np.ascontiguousarray(valid_mask[y:y + _ROWS])
                try:
                    if native_fn(idx_c, result[y:y + _ROWS], int(count), mask_c, 0) != 0:
                        ok = False
                        break
                except (ImportError, OSError, RuntimeError, AttributeError, ValueError, TypeError):
                    ok = False
                    break
            if ok:
                _cancel(should_cancel)
        if ok:
            return result
    result = np.zeros(index.shape, dtype=np.uint16)
    for y in range(0, index.shape[0], _ROWS):
        _cancel(should_cancel)
        positions = index[y:y + _ROWS]
        valid = np.isfinite(positions) & (valid_mask[y:y + _ROWS] if valid_mask is not None else True)
        values = np.clip(positions[valid].astype(np.float64), 0, 1)
        result[y:y + _ROWS][valid] = np.floor(values * (count - 1) + 0.5).astype(np.uint16) + 1
    _cancel(should_cancel)
    return result

def render_indices(indices, frames, should_cancel=None):
    """Copy source pixels; promote 8-bit values when the stack contains 16-bit frames."""
    indices = np.asarray(indices)
    if indices.ndim != 2 or indices.dtype != np.uint16:
        raise ValueError("Source indices must be a two-dimensional uint16 map")
    if not 2 <= len(frames) <= 65535:
        raise ValueError("Source-index render requires 2 to 65535 frames")
    first = np.asarray(frames[0])
    if first.dtype not in (np.uint8, np.uint16) or first.shape[:2] != indices.shape:
        raise ValueError("Source frames must match the map and use 8- or 16-bit pixels")
    if first.ndim not in (2, 3):
        raise ValueError("Unsupported source frame shape")
    output_dtype = np.uint8
    for frame in frames:
        if frame.shape != first.shape or frame.dtype not in (np.uint8, np.uint16):
            raise ValueError("Source frames must have matching shapes and use 8- or 16-bit pixels")
        if frame.dtype == np.uint16:
            output_dtype = np.uint16
    result = np.zeros(first.shape, dtype=output_dtype)
    native = _native_render_indices() if indices.size and first.size and all(isinstance(frame, np.ndarray) for frame in frames) else None
    frame_list = list(frames) if native is not None else None

    def _promote(values):
        return values.astype(np.uint16) * 257 if output_dtype == np.uint16 and values.dtype == np.uint8 else values

    for y in range(0, indices.shape[0], _ROWS):
        _cancel(should_cancel)
        selection = indices[y:y + _ROWS]
        if native is not None:
            try:
                code = native(indices, frame_list, result, y, min(y + _ROWS, indices.shape[0]))
            except (ImportError, OSError, RuntimeError, AttributeError, ValueError, TypeError):
                native = None
            else:
                if code == 0:
                    continue
                if code == 1:
                    raise ValueError("Source index exceeds the number of frames")
                native = None
        counts = np.bincount(selection.ravel())
        if counts.size > len(frames) + 1:
            raise ValueError("Source index exceeds the number of frames")
        numbers, destination = np.flatnonzero(counts[1:]) + 1, result[y:y + _ROWS]
        if len(numbers) <= 4:
            for number in numbers:
                _cancel(should_cancel)
                mask = selection == number
                destination[mask] = _promote(frames[number - 1][y:y + _ROWS][mask])
            continue
        order, flat, start = np.argsort(selection, axis=None, kind="stable"), destination.reshape(selection.size, *destination.shape[2:]), counts[0]
        for number in numbers:
            _cancel(should_cancel)
            positions, start = order[start:start + counts[number]], start + counts[number]
            frame = frames[number - 1][y:y + _ROWS]
            if frame.flags.c_contiguous:
                values = frame.reshape(flat.shape)[positions]
            else:
                rows, cols = np.divmod(positions, selection.shape[1])
                values = frame[rows, cols]
            flat[positions] = _promote(values)
    _cancel(should_cancel)
    return result

def _fast_percentile_positive(energy: np.ndarray, peak: float, pct: float) -> float:
    import cv2
    if energy.size <= 262144:
        return float(np.percentile(energy, pct))
    n_bins, upper = 8192, float(peak) * (1.0 + 1e-6)
    hist = cv2.calcHist([energy], [0], None, [n_bins], [0.0, upper]).ravel()
    target, cdf = (pct / 100.0) * float(energy.size), np.cumsum(hist, dtype=np.float64)
    if (idx := int(np.searchsorted(cdf, target, side="left"))) >= n_bins:
        return peak
    prev_c = float(cdf[idx - 1]) if idx > 0 else 0.0
    return min(peak, (idx + max(0.0, min(1.0, (target - prev_c) / max(float(cdf[idx]) - prev_c, 1.0)))) * (upper / n_bins))

def _to_gray_for_contrast(arr: np.ndarray) -> np.ndarray:
    import cv2
    if arr.ndim == 3 and arr.shape[2] == 4:
        arr = arr[..., :3]
    native, floating = arr.dtype in (np.uint8, np.uint16), np.issubdtype(arr.dtype, np.floating)
    if arr.ndim == 3 and arr.shape[2] == 3:
        gray = cv2.cvtColor(np.ascontiguousarray(arr) if native else np.ascontiguousarray(arr, dtype=np.float32), cv2.COLOR_BGR2GRAY)
    elif arr.ndim == 3:
        gray = np.mean(arr, axis=2, dtype=np.float32)
    else:
        gray = np.ascontiguousarray(arr) if native else (np.array(arr, dtype=np.float32, copy=True) if floating else np.ascontiguousarray(arr, dtype=np.float32))
    if floating:
        np.nan_to_num(gray, copy=False, nan=0.0, posinf=1.0, neginf=0.0)
        if (hi := float(cv2.minMaxLoc(gray)[1]) if gray.size else 1.0) > 1.0:
            gray *= np.float32(1.0 / hi)
        np.clip(gray, 0.0, 1.0, out=gray)
    return gray

def compute_contrast_map(
    image: np.ndarray, *, bit_depth: int = 16, method: str = "hybrid",
    colormap: str | None = None, percentile: float = 99.5,
) -> np.ndarray:
    """Compute a normalized local contrast energy map from a single image."""
    import cv2
    arr = np.asarray(image)
    if arr.size == 0 or arr.ndim not in (2, 3):
        raise ValueError("Contrast map requires a non-empty 2D or 3D image")
    if (mode := str(method or "hybrid").strip().lower()) not in ("hybrid", "tenengrad", "laplacian"):
        raise ValueError(f"Unsupported contrast map method: {method!r}")
    if not colormap and int(bit_depth) not in (8, 16):
        raise ValueError(f"Unsupported contrast map bit_depth: {bit_depth!r}")
    gray = _to_gray_for_contrast(arr)
    if mode in ("hybrid", "tenengrad"):
        energy = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
        buf2 = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
        cv2.magnitude(energy, buf2, magnitude=energy)
        if (t_max := float(cv2.minMaxLoc(energy)[1])) > 0.0:
            energy *= np.float32((0.65 if mode == "hybrid" else 1.0) / t_max)
        if mode == "hybrid":
            cv2.Laplacian(gray, cv2.CV_32F, dst=buf2, ksize=3)
            np.abs(buf2, out=buf2)
            if (l_max := float(cv2.minMaxLoc(buf2)[1])) > 0.0:
                cv2.addWeighted(energy, 1.0, buf2, 0.35 / l_max, 0.0, dst=energy)
        del buf2
    else:
        energy = cv2.Laplacian(gray, cv2.CV_32F, ksize=3)
        np.abs(energy, out=energy)
        if (l_max := float(cv2.minMaxLoc(energy)[1])) > 0.0:
            energy *= np.float32(1.0 / l_max)
    del gray
    if (peak := float(cv2.minMaxLoc(energy)[1]) if energy.size else 0.0) <= 0.0:
        if colormap:
            from utils import colormap as cmap
            return cmap.colorize(energy, str(colormap))
        return np.zeros(energy.shape, dtype=np.uint8 if int(bit_depth) == 8 else np.uint16)
    pct = float(percentile)
    scale = _fast_percentile_positive(energy, peak, pct) if 0.0 < pct < 100.0 else peak
    scale = peak if scale <= 1e-8 else scale
    if colormap:
        energy *= np.float32(1.0 / scale)
        np.clip(energy, 0.0, 1.0, out=energy)
        from utils import colormap as cmap
        return cmap.colorize(energy, str(colormap))
    return cv2.addWeighted(energy, (255.0 if int(bit_depth) == 8 else 65535.0) / scale,
                           energy, 0.0, 0.0, dtype=cv2.CV_8U if int(bit_depth) == 8 else cv2.CV_16U)

def export_contrast_map(
    path: str, image: np.ndarray, *, bit_depth: int | None = None,
    method: str = "hybrid", colormap: str | None = None, should_cancel=None,
) -> bool:
    """Compute and atomically export a contrast map to PNG, TIFF, or 8-bit formats."""
    import os
    from utils.image_utils import get_imwrite_params, imwrite_auto

    ext = os.path.splitext(os.fspath(path))[1].lower()
    if bit_depth is None:
        bit_depth = 8 if colormap or ext not in (".png", ".tif", ".tiff") else 16
    return imwrite_auto(path, compute_contrast_map(image, bit_depth=bit_depth, method=method, colormap=colormap),
                        get_imwrite_params(ext), exif=b"", icc_profile=b"", should_cancel=should_cancel)
