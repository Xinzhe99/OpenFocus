"""Bounded OpenFocus B depth fusion and C weighted-pyramid fusion."""
import functools
from math import prod
import os
import sys
import threading

import numpy as np

from core.frame_storage import create_transient_frame as create_frame, frame_region
from fusion_methods._cpu_common import monotonic_progress, resolve_uncached, try_gpu_fuse
from fusion_methods._openfocus_execution import _current, configure_rows, execution_job, run_bands
from fusion_methods.openfocus_depth import _as_nd, _validate_feather, depth_map

_MERGE_TILE = 128
_MAX_MERGE_MASK_BYTES = 4 * 1024 * 1024
_JPEG_DEPTH_PROXY_MIN_PIXELS = 8_000_000



def _row_workers() -> int:
    job = _current.get()
    return max(1, int(job.workers)) if (job is not None and job.row_mode) else 1

def _inputs(input_source, img_resize, should_cancel):
    from fusion_methods.openfocus_ab import _collect_images
    frames = _collect_images(input_source, normalize=False, should_cancel=should_cancel)
    if len(frames) > 65536:
        raise ValueError('OpenFocus depth requires between 2 and 65536 source frames')
    shape = frames[0].shape
    if img_resize is not None:
        shape = (int(img_resize[1]), int(img_resize[0])) + shape[2:]
    return frames, shape

def _depth(frames, shape, img_resize, kernel_size, smoothing, should_cancel,
           depth_override, thread_count, progress_callback=None, *, return_codes=False,
           half_resolution=False, preserve_detail=False, feather=0, use_gpu=True, gpu=None,
           live_preview=None, depth_override_is_codes=False):
    if depth_override is None:
        return depth_map(frames, img_resize, kernel_size, smoothing, should_cancel,
                         progress_callback=progress_callback, thread_count=thread_count,
                         return_codes=return_codes, half_resolution=half_resolution,
                         preserve_detail=preserve_detail, feather=feather, use_gpu=use_gpu,
                         _gpu=gpu, _live_preview=live_preview)
    depth = np.asarray(depth_override)
    if depth.shape != shape[:2]:
        raise ValueError("depth_override must match the source height and width")
    if depth_override_is_codes:
        return depth
    depth = depth.astype(np.float32, copy=False)
    if return_codes:
        return np.rint(depth.astype(np.float64) * (65535 // max(1, len(frames) - 1))).astype(np.int64)
    return depth

def _source_codes(source, img_resize, should_cancel):
    from core.source_frames import resolve_frame
    from fusion_methods._openfocus_pixels import frame_codes
    from fusion_methods.openfocus_ab import _check_cancel
    _check_cancel(should_cancel)
    frame = resolve_frame(source, should_cancel=should_cancel)
    _check_cancel(should_cancel)
    if img_resize is None and frame.dtype in (np.uint8, np.uint16):
        return frame, 256 if frame.dtype == np.uint8 else 1
    return frame_codes(frame, img_resize, should_cancel), 1

def _merge_codes(accumulator, current, depth, index, count, should_cancel,
                 *, source_scale=1, gpu=None, tiles=None, row_span=None):
    from fusion_methods.openfocus_ab import _check_cancel
    step, first = 65535 // max(1, count - 1), index == 0
    tile_offset = 0
    if row_span is not None and not first and gpu is None:
        # Rows outside the frame's active span can never pass the per-pixel
        # depth test, so restricting the merge to the spanned 128-row tile
        # bands is bit-identical to merging every row.
        height = accumulator.shape[0]
        y0 = max(0, min(int(row_span[0]), height))
        y1 = max(y0, min(int(row_span[1]), height))
        if y1 <= y0:
            return None
        base = (y0 // _MERGE_TILE) * _MERGE_TILE
        stop = min(height, ((y1 + _MERGE_TILE - 1) // _MERGE_TILE) * _MERGE_TILE)
        accumulator, current, depth = accumulator[base:stop], current[base:stop], depth[base:stop]
        tile_offset = base // _MERGE_TILE
        if tiles is not None:
            tiles = tiles[tile_offset:min(tiles.shape[0], (stop + _MERGE_TILE - 1) // _MERGE_TILE)]
    if gpu is not None:
        from fusion_methods._openfocus_gpu import GpuError, log_fallback
        from fusion_methods._openfocus_kernels import merge_rows
        for start in range(0, current.shape[0], gpu.rows):
            _check_cancel(should_cancel)
            stop = min(start + gpu.rows, current.shape[0])
            if gpu is not None:
                gpu.acquire(should_cancel)
                try:
                    try:
                        gpu.band(accumulator[start:stop], current[start:stop],
                                 depth[start:stop], index, step, source_scale, first)
                        gpu.used = True
                        continue
                    except GpuError as exc:
                        gpu.failed = True
                        log_fallback(exc)
                finally:
                    gpu.release()
                gpu = None
            merge_rows(accumulator, current, depth, index, step, start, stop, source_scale, first, False)
        return gpu

    km, dm = sys.modules.get('fusion_methods._openfocus_kernels'), sys.modules.get('fusion_methods._openfocus_depth_rows')
    hooks_default = ((km is None or km.merge_rows is getattr(km, '_DEFAULT_MERGE_ROWS', None))
                     and (dm is None or dm.merge_active_rows is getattr(dm, '_DEFAULT_MERGE_ACTIVE_ROWS', None)))
    if (hooks_default and accumulator.dtype == np.uint16 and current.dtype in (np.uint8, np.uint16)
            and depth.dtype == np.uint16 and depth.strides[1] == 2):
        from core._native import load_native
        if (native := load_native()) is not None and hasattr(native, 'of_b_merge_frame_parallel'):
            ft_u8 = np.ascontiguousarray(tiles, dtype=np.bool_).view(np.uint8) if (tiles is not None and not first) else None
            _check_cancel(should_cancel)
            native.of_b_merge_frame_parallel(_as_nd(accumulator), _as_nd(current), _as_nd(depth),
                                             int(index), int(step), int(source_scale), bool(first),
                                             ft_u8, int(_MERGE_TILE), _row_workers())
            _check_cancel(should_cancel)
            return None

    if tiles is not None and not first:
        from fusion_methods._openfocus_depth_rows import merge_active_rows
        run_bands(current.shape[0], _MERGE_TILE, lambda s, e: (
            _check_cancel(should_cancel),
            merge_active_rows(accumulator[s:e], current[s:e], depth[s:e],
                              index, step, source_scale, tiles[s // _MERGE_TILE], _MERGE_TILE),
        ))
        return None
    from fusion_methods._openfocus_kernels import merge_rows
    run_bands(current.shape[0], 128, lambda s, e: (
        _check_cancel(should_cancel),
        merge_rows(accumulator, current, depth, index, step, s, e, source_scale, first, False),
    ))
    return None


_DEFAULT_MERGE_CODES = _merge_codes

def _output_codes(codes, frames, should_cancel, *, source_scale=1):
    from fusion_methods.openfocus_ab import _check_cancel
    is_8bit = all(frame.dtype == np.uint8 for frame in frames)
    output = create_frame(codes.shape, np.uint8 if is_8bit else np.float32)
    if codes.dtype == np.uint16 and source_scale == 1:
        km = sys.modules.get('fusion_methods._openfocus_kernels')
        hooks_default = (km is None or (
            km.output_u16_to_f32_rows is getattr(km, '_DEFAULT_OUTPUT_U16_TO_F32_ROWS', None)
            and km.output_u16_to_u8_rows is getattr(km, '_DEFAULT_OUTPUT_U16_TO_U8_ROWS', None)))
        if hooks_default and (codes.ndim != 2 or (codes.strides[1] == 2 and output.strides[1] == output.itemsize)):
            from core._native import load_native
            if (native := load_native()) is not None and hasattr(native, 'of_output_codes_parallel'):
                _check_cancel(should_cancel)
                native.of_output_codes_parallel(_as_nd(codes), _as_nd(output), bool(is_8bit), False,
                                                float(np.float32(255.0 / 65535.0)), _row_workers())
                _check_cancel(should_cancel)
                return output
        if not is_8bit:
            from fusion_methods._openfocus_kernels import output_u16_to_f32_rows
            factor = np.float32(255.0 / 65535.0)
            run_bands(codes.shape[0], 128, lambda s, e: (_check_cancel(should_cancel), output_u16_to_f32_rows(codes, output, s, e, factor)))
            return output

    def convert(start, stop):
        _check_cancel(should_cancel)
        rows = slice(start, stop)
        if is_8bit:
            output[rows] = codes[rows] if source_scale == 256 else codes[rows] >> 8
        else:
            block = codes[rows].astype(np.float32)
            if source_scale != 1:
                block *= np.float32(source_scale)
            output[rows] = block * np.float32(255.0 / 65535.0)

    run_bands(codes.shape[0], 128, convert, scratch_bytes=min(128, codes.shape[0]) * int(np.prod(codes.shape[1:])) * 8)
    return output

def _active_sources(depth, count, should_cancel, *, tiles=None):
    from fusion_methods.openfocus_ab import _check_cancel
    active = np.zeros(count, dtype=bool)
    active[0] = True
    step = 65535 // (count - 1)
    km = sys.modules.get('fusion_methods._openfocus_kernels')
    hooks_default = km is None or km.active_source_rows is getattr(km, '_DEFAULT_ACTIVE_SOURCE_ROWS', None)
    if (hooks_default and depth.dtype == np.uint16 and depth.strides[1] == 2
            and (tiles is None or (tiles.dtype == np.bool_ and tiles.flags.c_contiguous))):
        from core._native import load_native
        if (native := load_native()) is not None and hasattr(native, 'of_b_active_sources_parallel'):
            _check_cancel(should_cancel)
            native.of_b_active_sources_parallel(
                _as_nd(depth), int(step), _as_nd(active.view(np.uint8)),
                None if tiles is None else _as_nd(tiles.view(np.uint8)), int(_MERGE_TILE), _row_workers())
            _check_cancel(should_cancel)
            return active

    from fusion_methods._openfocus_kernels import active_source_rows
    if tiles is None:
        lock = threading.Lock()

        def mark_bands(start, stop):
            _check_cancel(should_cancel)
            local = np.zeros(count, dtype=bool)
            active_source_rows(depth, step, local, start, stop)
            with lock:
                np.logical_or(active, local, out=active)

        run_bands(depth.shape[0], _MERGE_TILE, mark_bands)
    else:
        def mark(start, stop):
            _check_cancel(should_cancel)
            for col, left in enumerate(range(0, depth.shape[1], _MERGE_TILE)):
                active_source_rows(depth[start:stop, left:left + _MERGE_TILE], step,
                                   tiles[start // _MERGE_TILE, col], 0, stop - start)

        run_bands(depth.shape[0], _MERGE_TILE, mark)
        active |= tiles.any(axis=(0, 1))
    return active


def _active_row_spans(depth, count, should_cancel):
    """Per-frame ``[row_min, row_max)`` spans the ordered merge may restrict itself to.

    Frame 0 initializes the accumulator and spans every row. For ``k >= 1`` a
    pixel whose depth code ``q`` floor-divides by ``step`` into ``k``, or into
    ``k - 1`` with a non-zero remainder, is exactly the set whose writes affect
    the output (the exact-multiple boundary write of frame ``k - 1`` is always
    overwritten by frame ``k``'s replacement write). Rows outside these spans
    are provably no-ops and can be skipped or decoded as a narrow band.
    """
    from fusion_methods.openfocus_ab import _check_cancel

    height = int(depth.shape[0])
    row_min = np.zeros(count, dtype=np.int64)
    row_max = np.full(count, height, dtype=np.int64)
    if count < 2 or height <= 0:
        return list(zip(row_min.tolist(), row_max.tolist()))
    step = 65535 // (count - 1)
    km = sys.modules.get('fusion_methods._openfocus_kernels')
    hooks_default = km is None or km.active_source_rows is getattr(km, '_DEFAULT_ACTIVE_SOURCE_ROWS', None)
    if hooks_default and step >= 1 and depth.dtype == np.uint16 and depth.strides[1] == 2:
        from core._native import load_native
        native = load_native()
        spans_fn = None if native is None else getattr(native, 'of_b_active_row_spans', None)
        if spans_fn is not None:
            _check_cancel(should_cancel)
            low = np.zeros(count, dtype=np.int64)
            high = np.full(count, height, dtype=np.int64)
            spans_fn(_as_nd(depth), int(step), low, high, int(count), _row_workers())
            return list(zip(low.tolist(), high.tolist()))

    _check_cancel(should_cancel)
    codes = np.asarray(depth)
    width = int(depth.shape[1])
    if count * height <= (1 << 26):
        sel = np.zeros((count, height), dtype=bool)
        block = max(1, min((1 << 22) // max(1, width), (1 << 20) // max(1, count)))
        for start in range(0, height, block):
            stop = min(height, start + block)
            rows_here = stop - start
            chunk = codes[start:stop]
            local_rows = np.arange(rows_here, dtype=np.int32)[:, None]
            if chunk.dtype.kind != 'u':
                # Only codes up to count * step can mark any frame; the exact
                # count * step boundary is frame count - 1's final write.
                limit = count * step
                inside = (chunk >= 0) & (chunk <= limit)
                chunk = chunk[inside]
                local_rows = np.broadcast_to(local_rows, codes[start:stop].shape)[inside]
            quotient_b, remainder_b = np.divmod(chunk, step)
            m = quotient_b.astype(np.int32)
            # A uint16 code never reaches count * step, so this only maps the
            # int64 override boundary onto frame count - 1.
            np.minimum(m, count - 1, out=m)
            low = m < count
            high = (remainder_b != 0) & (m + 1 < count)
            need = count * rows_here
            if low.any():
                packed = (m * rows_here + local_rows)[low]
                block_sel = np.bincount(packed, minlength=need).reshape(count, rows_here) > 0
            else:
                block_sel = np.zeros((count, rows_here), dtype=bool)
            if high.any():
                packed = ((m + 1) * rows_here + local_rows)[high]
                block_sel |= np.bincount(packed, minlength=need).reshape(count, rows_here) > 0
            # sel[k] now holds exactly the rows frame k can output-affect.
            sel[:, start:stop] |= block_sel
        hit = sel.any(axis=1)
        first = np.argmax(sel, axis=1)
        last = height - 1 - np.argmax(sel[:, ::-1], axis=1)
        row_min = np.where(hit, first, 0).astype(np.int64)
        row_max = np.where(hit, last + 1, height).astype(np.int64)
    else:
        quotient = codes // step
        remainder = codes % step
        quotient = np.where((quotient == count) & (remainder == 0), count - 1, quotient)
        for k in range(1, count):
            hit = (quotient == k) | ((quotient == k - 1) & (remainder != 0))
            rows = np.flatnonzero(hit.any(axis=1))
            if rows.size:
                row_min[k], row_max[k] = int(rows[0]), int(rows[-1]) + 1
    row_min[0], row_max[0] = 0, height
    return list(zip(row_min.tolist(), row_max.tolist()))


def _tile_row_spans(tiles, height):
    """Conservative ``[row_min, row_max)`` spans from per-tile activity."""
    hit = tiles.any(axis=1)
    first = np.argmax(hit, axis=0) * _MERGE_TILE
    stop = (hit.shape[0] - np.argmax(hit[::-1], axis=0)) * _MERGE_TILE
    spanned = hit.any(axis=0)
    spanned[0] = False
    row_min = np.where(spanned, first, 0)
    row_max = np.where(spanned, np.minimum(stop, height), height)
    return list(zip(row_min.tolist(), row_max.tolist()))


def _band_frame_resolvable(source):
    """True when ``resolve_region`` can produce a row band without a full-frame decode."""
    from core import openfocus_alignment as _oa
    from core.source_frames import (
        PreparedFrame, ProcessedFrame, RetainedFrame, _crop_pixels, _match_alignment_processor,
        is_direct_rgb_tiff)

    if is_direct_rgb_tiff(source):
        return True
    if type(source) is not ProcessedFrame or isinstance(source, (PreparedFrame, RetainedFrame)):
        return False
    current = source
    while (type(current) is ProcessedFrame and not isinstance(current, (PreparedFrame, RetainedFrame))
           and isinstance(current.processor, functools.partial) and current.processor.func is _crop_pixels):
        current = current.source
    if type(current) is not ProcessedFrame or isinstance(current, (PreparedFrame, RetainedFrame)):
        return False
    warp = _match_alignment_processor(current.processor)
    if warp is None:
        return False
    kind, _target, _interpolation, _cancel = warp
    if kind == 'perspective':
        return True
    if kind == 'alignment':
        return (current.processor.func is _oa.apply_alignment
                and _oa.apply_alignment is _oa._ORIGINAL_APPLY_ALIGNMENT)
    if kind == 'translation':
        return (current.processor.func is _oa.apply_translation
                and _oa.apply_translation is _oa._ORIGINAL_APPLY_TRANSLATION)
    return False


class _DepthProxyList(list):
    def __init__(self, items, prefetcher=None):
        super().__init__(items)
        self._prefetcher = prefetcher

    def start(self) -> None:
        if self._prefetcher is not None:
            self._prefetcher.start()

    def close(self) -> None:
        if self._prefetcher is not None:
            self._prefetcher.close()

def _jpeg_proxy_chain(frame):
    """JPEG proxy geometry chain, tolerating an EXIF orientation.

    ``unwrap_jpeg_proxy_source`` rejects rotated sources, but the depth proxy's
    DCT decode re-applies orientation itself (``_decode_jpeg_dct``), so a
    relaxed tail keeps rotated JPEG stacks on the half-resolution proxy path
    instead of decoding every full-resolution frame.
    """
    from core.image_loader import _JPEG_EXTENSIONS
    from core.raw_proxy import unwrap_geometry_chain, unwrap_jpeg_geometry_chain
    from core.source_frames import SourceFrame

    chain = unwrap_jpeg_geometry_chain(frame)
    if chain is not None:
        return chain

    def tail(current):
        if (type(current) is not SourceFrame or current.transforms or current.scale != 1.0
                or not current.path or not current.fingerprint
                or os.path.splitext(current.path)[1].lower() not in _JPEG_EXTENSIONS
                or current._rgb_tiff_offset is not None
                or len(current.shape) != 3 or current.shape[2] != 3
                or np.dtype(current.dtype) != np.dtype(np.uint8)
                or current._jpeg_single_scan is not True):
            return None
        return current

    return unwrap_geometry_chain(frame, tail)


def _depth_proxy_frames(frames, shape, should_cancel, thread_count=None):
    if min(shape[:2]) < 256:
        return None
    from core import frame_resolution_cache as _frc
    from core.multi_focus_fusion import _SlidingRawPrefetcher, memory_budget_bytes
    from core.raw_proxy import (
        apply_proxy_geometry_ops, decode_raw_luma_proxy, decode_raw_rgb_proxy,
        estimate_raw_proxy_decode_bytes, unwrap_raw_geometry_chain,
    )
    from core.resource_policy import ResourceLimitError, require_memory
    from core.source_frames import ProcessedFrame, _matched_strip
    from utils.image_utils import _exposure_gain_for_means, _exposure_mean, apply_exposure_gain

    scope = _frc.current()
    for frame in frames:
        if isinstance(frame, np.ndarray) or (
                (scope is not None and scope.get(frame, should_cancel=should_cancel) is not None)
                or (hasattr(frame, 'cached_pixels') and frame.cached_pixels() is not None)):
            return None
    jpeg_chains = [_jpeg_proxy_chain(frame) for frame in frames]
    jpeg_proxy = (shape[0] * shape[1] >= _JPEG_DEPTH_PROXY_MIN_PIXELS
                  and all(chain is not None for chain in jpeg_chains))
    chains = (jpeg_chains if jpeg_proxy
              else [unwrap_raw_geometry_chain(frame) for frame in frames])
    if any(chain is None for chain in chains):
        return None

    half_h, half_w = max(1, shape[0] // 2), max(1, shape[1] // 2)
    dummy, inner_frames = np.empty((0,), dtype=np.uint16), []
    # Depth compares activity across frames, so all RAW proxies must share a decoder: with exposure matching, the
    # reference frame (no exposure step) takes the RGB branch too instead of the brighter, noisier luma branch.
    rgb_branch = not jpeg_proxy and any(kind == 'exposure' for _root, ops in chains for kind, _p, _s in ops)

    for frame, (root_source, ops) in zip(frames, chains):
        def _resolve_proxy(_unused, *, _root=root_source, _ops=ops, _is_jpeg=jpeg_proxy):
            import cv2
            from core.openfocus_alignment import _decode_jpeg_dct
            from fusion_methods._openfocus_pixels import frame_gray_codes
            exp_idx = next((i for i, (kind, _p, _s) in enumerate(_ops) if kind == 'exposure'), None)
            if _is_jpeg:
                rgb = _decode_jpeg_dct(_root.path, 0.5, _root.orientation, should_cancel)
                if rgb is None:
                    return None
                if exp_idx is not None:
                    _kind, proc, _out_shape = _ops[exp_idx]
                    cur = apply_proxy_geometry_ops(rgb, _root.shape, _ops[:exp_idx], should_cancel=should_cancel)
                    if cur is None:
                        return None
                    gain = proc.gain
                    if gain is None:
                        mean = _exposure_mean(cur, should_cancel, normalize_uint16=True, match_rgb=isinstance(proc.target, tuple))
                        gain = _exposure_gain_for_means(mean, proc.target)
                    if gain != 1.0:
                        cur = (_matched_strip if proc.target is not None else apply_exposure_gain)(cur, gain)
                    if _ops[exp_idx + 1:]:
                        cur = apply_proxy_geometry_ops(cur, _ops[exp_idx][2], _ops[exp_idx + 1:], should_cancel=should_cancel)
                        if cur is None:
                            return None
                else:
                    cur = apply_proxy_geometry_ops(rgb, _root.shape, _ops, should_cancel=should_cancel)
                    if cur is None:
                        return None
                gray = frame_gray_codes(cur, None, should_cancel, depth_color=True)
            elif exp_idx is None and rgb_branch:
                rgb = decode_raw_rgb_proxy(_root, half_w, dtype=_root.dtype, should_cancel=should_cancel)
                cur = None if rgb is None else apply_proxy_geometry_ops(rgb, _root.shape, _ops, should_cancel=should_cancel)
                if cur is None:
                    return None
                gray = frame_gray_codes(cur, None, should_cancel, depth_color=True)
            elif exp_idx is not None:
                _kind, proc, _out_shape = _ops[exp_idx]
                rgb = decode_raw_rgb_proxy(_root, half_w, dtype=_root.dtype, should_cancel=should_cancel)
                cur = None if rgb is None else apply_proxy_geometry_ops(rgb, _root.shape, _ops[:exp_idx], should_cancel=should_cancel)
                if cur is None:
                    return None
                gain = proc.gain
                if gain is None:
                    mean = _exposure_mean(cur, should_cancel, normalize_uint16=True, match_rgb=isinstance(proc.target, tuple))
                    gain = _exposure_gain_for_means(mean, proc.target)
                if gain != 1.0:
                    cur = (_matched_strip if proc.target is not None else apply_exposure_gain)(cur, gain)
                if _ops[exp_idx + 1:]:
                    cur = apply_proxy_geometry_ops(cur, _ops[exp_idx][2], _ops[exp_idx + 1:], should_cancel=should_cancel)
                    if cur is None:
                        return None
                gray = frame_gray_codes(cur, None, should_cancel, depth_color=True)
            else:
                luma = decode_raw_luma_proxy(_root, half_w, dtype=np.uint16, should_cancel=should_cancel)
                cur = None if luma is None else apply_proxy_geometry_ops(luma, _root.shape, _ops, should_cancel=should_cancel)
                if cur is None:
                    return None
                gray = cur if cur.dtype == np.uint16 else (cur.astype(np.uint16) << 8)
            if gray.shape != (half_h, half_w):
                gray = cv2.resize(gray, (half_w, half_h), interpolation=cv2.INTER_AREA)
            return np.ascontiguousarray(gray, dtype=np.uint16)

        def _make_processor(resolver=_resolve_proxy, orig=frame):
            def _run(_unused):
                if (out := resolver(None)) is not None:
                    return out
                import cv2
                from fusion_methods._openfocus_pixels import frame_gray_codes
                full = resolve_uncached(orig, should_cancel=should_cancel)
                gray = frame_gray_codes(full, None, should_cancel, depth_color=True)
                del full
                return cv2.resize(gray, (half_w, half_h), interpolation=cv2.INTER_AREA)
            return _run

        inner_frames.append(ProcessedFrame(
            source=dummy, processor=_make_processor(), shape=(half_h, half_w),
            dtype=np.dtype(np.uint16), should_cancel=should_cancel,
            scratch_bytes=half_h * half_w * 8, store_source=False))

    if len(inner_frames) < 2 or thread_count == 1:
        return _DepthProxyList(inner_frames)
    budget, per_proxy_bytes = memory_budget_bytes(), max(1, half_h * half_w * 8)
    decode_workspace = max([
        (root_source.shape[0] * root_source.shape[1] * 3 // 2 + half_h * half_w * 8) if is_jpeg
         else estimate_raw_proxy_decode_bytes(root_source, half_w, is_luma=not rgb_branch)
         for (root_source, _ops), is_jpeg in zip(chains, [jpeg_proxy] * len(chains))],
        default=per_proxy_bytes)
    per_slot_bytes = per_proxy_bytes + max(per_proxy_bytes, decode_workspace)
    depth = min(4, len(inner_frames), max(1, int(thread_count or 4)), max(1, budget // per_slot_bytes))
    while depth > 1:
        try:
            require_memory(depth * per_slot_bytes, user_limit=budget)
            break
        except ResourceLimitError:
            depth -= 1
    if depth < 2:
        return _DepthProxyList(inner_frames)
    prefetcher = _SlidingRawPrefetcher(list(enumerate(inner_frames)), depth, should_cancel, omp_workers=depth)
    wrapped = [
        ProcessedFrame(
            source=dummy, processor=lambda _unused, _i=idx, _orig=inner: prefetcher.take(_i, _orig),
            shape=(half_h, half_w), dtype=np.dtype(np.uint16), should_cancel=should_cancel,
            scratch_bytes=per_proxy_bytes, store_source=False)
        for idx, inner in enumerate(inner_frames)
    ]
    return _DepthProxyList(wrapped, prefetcher=prefetcher)

def _iter_active_merge_sources(frames, active, max_slots: int, prepare_fn, thread_count, should_cancel):
    from core.raw_proxy import raw_decode_openmp_scope
    from core.registration import carry_warp_accelerator, deferred_alignment_pipeline
    from fusion_methods import _frame_prefetch

    total_frames = len(frames)
    if total_frames == 0:
        return
    next_hint = 0

    def hint_next(_pos, idx: int) -> None:
        nonlocal next_hint
        if next_hint > idx:
            return
        next_hint = idx + 1
        while next_hint < total_frames and not active[next_hint]:
            next_hint += 1
        _frame_prefetch._read_ahead_item(frames, next_hint)

    job = _current.get() if max_slots > 0 else None
    effective_slots = (0 if (job is not None and job.thread_count == 1) or thread_count == 1
                       else max(0, min(int(max_slots), total_frames - 1)))
    allow_omp = thread_count != 1 and (job is None or job.thread_count != 1)
    workers = max(1, min(effective_slots, max(3, (os.cpu_count() or 4) // 2))) if effective_slots > 0 else 1

    def prepare_bounded(_pos, idx: int, cancelled):
        if active[idx] and allow_omp and effective_slots > 0 and total_frames >= 2:
            with raw_decode_openmp_scope(workers):
                return prepare_fn(idx, frames[idx], cancelled)
        return prepare_fn(idx, frames[idx], cancelled)

    if effective_slots <= 0 or total_frames < 2:
        yield from _frame_prefetch._iter_prefetched_pool(range(total_frames), prepare_bounded, slots=0, max_workers=1,
                                                        should_cancel=should_cancel, on_yield=hint_next, use_native_limit=False)
        return
    with deferred_alignment_pipeline() as timing_pipeline:
        yield from _frame_prefetch._iter_prefetched_pool(
            range(total_frames), carry_warp_accelerator(prepare_bounded), slots=effective_slots, max_workers=workers,
            should_cancel=should_cancel, timing_pipeline=timing_pipeline, on_yield=hint_next, use_native_limit=False,
        )

@execution_job
def openfocus_b_impl(input_source, img_resize=None, kernel_size: int = 17, thread_count: int = None,
                     depth_smoothing: float = 1.44, should_cancel=None, depth_override=None, progress_callback=None,
                     *, feather: int = 0, use_gpu: bool = True, device_callback=None, focus_callback=None,
                     live_preview=None, _depth_override_is_codes=False,
                     device_ingest=None, device_epilogue=None):
    """Fuse source codes, optionally accelerating ordered merge on an OpenCL GPU."""
    _validate_feather(feather)
    from core import resource_policy, source_frames
    from core.multi_focus_fusion import memory_budget_bytes
    from fusion_methods import _frame_prefetch
    from fusion_methods._openfocus_gpu import GpuError, log_fallback
    from fusion_methods.openfocus_ab import _check_cancel

    frames, shape = _inputs(input_source, img_resize, should_cancel)
    configure_rows(frames, img_resize, 'openfocus_b', thread_count, should_cancel)
    smoothing, count = (1.44 if depth_smoothing is None else float(depth_smoothing)), len(frames)
    activity_steps = count if depth_override is None else 0
    total = activity_steps + count + 1
    if progress_callback is not None:
        progress_callback(0, total)
    _check_cancel(should_cancel)
    gpu = None
    if use_gpu:
        from fusion_methods._openfocus_gpu import Merge
        try:
            merge_plans = {}
            if device_ingest is not None:
                merge_plans['device_ingest'] = device_ingest
            if device_epilogue is not None:
                merge_plans['device_epilogue'] = device_epilogue
            gpu = Merge(shape[1], 1 if len(shape) == 2 else shape[2], **merge_plans)
        except GpuError as exc:
            if getattr(device_ingest, 'is_streaming', False):
                raise
            log_fallback(exc)
    from fusion_methods._gpu_ingest_helper import require_streaming_device_path
    require_streaming_device_path(device_ingest, gpu is not None, 'OpenFocus B')
    gpu_state = gpu
    depth_progress = (lambda idx, _tot: progress_callback(idx + 1, total)) if progress_callback is not None else None
    from fusion_methods._openfocus_gpu_dispatch import half_jpeg_depth_eligible
    use_gpu_half_jpeg = gpu is not None and depth_override is None and half_jpeg_depth_eligible(frames, img_resize, False)
    depth_proxies = (None if (use_gpu_half_jpeg or getattr(device_ingest, 'is_streaming', False)) else
                     _depth_proxy_frames(frames, shape, should_cancel, thread_count=thread_count)
                     if (depth_override is None and img_resize is None) else None)
    if depth_proxies is not None:
        from fusion_methods._openfocus_resample import expand_depth
        try:
            depth_proxies.start()
            half_depth = _depth(depth_proxies, depth_proxies[0].shape, None, kernel_size, smoothing * (5.0 / 1.2),
                                should_cancel, None, thread_count, depth_progress, return_codes=True,
                                half_resolution=False, preserve_detail=False, feather=feather,
                                use_gpu=use_gpu, gpu=None, live_preview=live_preview, depth_override_is_codes=False)
            depth = expand_depth(half_depth, shape[:2], should_cancel)
            del half_depth
        finally:
            depth_proxies.close()
            del depth_proxies
    else:
        from fusion_methods.openfocus_depth import _half_jpeg_pass_eligible, openfocus_b_use_half_depth
        use_half_depth = depth_override is None and openfocus_b_use_half_depth(shape[0], shape[1], img_resize)
        half_jpeg_shortcut = (use_half_depth and img_resize is None
                              and all(_half_jpeg_pass_eligible(frame) for frame in frames))
        depth = _depth(frames, shape, img_resize, kernel_size, smoothing * (5.0 / 1.2),
                       should_cancel, depth_override, thread_count, depth_progress,
                       return_codes=True, half_resolution=use_half_depth,
                       preserve_detail=bool(use_half_depth and not half_jpeg_shortcut),
                       feather=feather, use_gpu=use_gpu, gpu=gpu, live_preview=live_preview,
                       depth_override_is_codes=_depth_override_is_codes)
    if gpu is not None and gpu.failed:
        gpu = None
    is_8bit = all(frame.dtype == np.uint8 for frame in frames)
    channels = 1 if len(shape) == 2 else int(shape[2])
    km, dm = sys.modules.get('fusion_methods._openfocus_kernels'), sys.modules.get('fusion_methods._openfocus_depth_rows')
    merge_hooks_default = (
        _merge_codes is _DEFAULT_MERGE_CODES
        and (km is None or km.merge_rows is getattr(km, '_DEFAULT_MERGE_ROWS', None))
        and (dm is None or dm.merge_active_rows is getattr(dm, '_DEFAULT_MERGE_ACTIVE_ROWS', None))
    )
    from fusion_methods._openfocus_gpu import Merge as _GpuMerge
    rf = getattr(_GpuMerge, 'resident_frame', None)
    bm = getattr(_GpuMerge, 'begin_merge', None)
    gpu_merge_unpatched = (
        (rf is None or getattr(rf, '__qualname__', '') == 'Merge.resident_frame')
        and (bm is None or getattr(bm, '__qualname__', '') == 'Merge.begin_merge')
    )
    if merge_hooks_default and gpu_merge_unpatched and depth.dtype == np.uint16 and count >= 2 and channels in (1, 3, 4):
        from core._native import load_native
        can_gpu_pyr = (
            gpu is not None and not gpu.failed
            and type(gpu) is _GpuMerge
            and 'resident_frame' not in gpu.__dict__
            and 'begin_merge' not in gpu.__dict__
        )
        pyr_output = None
        if can_gpu_pyr:
            from fusion_methods._openfocus_gpu_b_pyr import GpuBPyramidMerge
            try:
                source_frames.SOURCE_CACHE.clear()
                pyr_output = GpuBPyramidMerge().fuse(
                    frames, depth, shape, img_resize, should_cancel,
                    progress_callback, activity_steps, total,
                    live_preview=live_preview, device_ingest=device_ingest,
                    device_epilogue=device_epilogue,
                )
                gpu.used = True
            except GpuError as exc:
                if getattr(device_ingest, 'is_streaming', False):
                    raise
                gpu.failed = True
                log_fallback(exc)
                gpu = None
        if pyr_output is None and (gpu is None or gpu.failed):
            if getattr(device_ingest, 'is_streaming', False):
                raise GpuError('OpenFocus B streaming device ingest requires GPU-resident merge')
            native = load_native()
            if native is not None and hasattr(native, 'OpenFocusBPyramidSession'):
                height, width = int(shape[0]), int(shape[1])
                n_threads = max(1, _row_workers())
                active = (_active_sources(depth, count, should_cancel)
                          if count >= 2 else None)
                source_frames.SOURCE_CACHE.clear()
                session = native.OpenFocusBPyramidSession(
                    height, width, channels, np.ascontiguousarray(depth, dtype=np.uint16), count, n_threads,
                    bool(is_8bit),
                )
                prepared_iter = None
                try:
                    def _prepare_b_pyr(_index, frame, cancelled):
                        _check_cancel(cancelled)
                        if active is not None and not active[_index]:
                            source_frames.validate_frame_source(frame)
                            return None
                        with source_frames.without_source_cache_growth(), source_frames.without_storing_resolved_frames():
                            pixels, scale = _source_codes(frame, img_resize, cancelled)
                        if tuple(pixels.shape) != tuple(shape):
                            raise ValueError('OpenFocus B requires frames with matching shapes')
                        return np.ascontiguousarray(pixels)

                    prepared_iter = _frame_prefetch._iter_prefetched(
                        frames, _prepare_b_pyr, enabled=count >= 2 and n_threads >= 2,
                        should_cancel=should_cancel, max_in_flight=2,
                    )
                    for index, pixels in prepared_iter:
                        _check_cancel(should_cancel)
                        if pixels is not None:
                            session.merge_frame(_as_nd(pixels), int(index), n_threads)
                            del pixels
                        if live_preview is not None:
                            live_preview.show_blend(depth, index, count)
                        if progress_callback is not None:
                            progress_callback(activity_steps + index + 1, total)
                    _check_cancel(should_cancel)
                    pyr_output = create_frame(shape, np.uint8 if is_8bit else np.float32)
                    session.finalize(_as_nd(pyr_output), bool(is_8bit), n_threads)
                finally:
                    if prepared_iter is not None:
                        prepared_iter.close()
                    session.release()
        if pyr_output is not None:
            if focus_callback is not None:
                focus_callback(depth, (65535 // (count - 1)) * (count - 1))
            del depth
            source_frames.SOURCE_CACHE.clear()
            _check_cancel(should_cancel)
            if progress_callback is not None:
                progress_callback(total, total)
            _check_cancel(should_cancel)
            if device_callback is not None:
                from fusion_methods._openfocus_gpu import device_status
                device_callback(device_status(gpu_state))
            return pyr_output
    active = tiles = result = output = None
    spans = None
    can_gpu_band = False
    merge_progress = activity_steps

    def prepare_merge_source(index, source, cancelled, *, resident_flag=False):
        _check_cancel(cancelled)
        if img_resize is None and source.shape != shape:
            raise ValueError('OpenFocus B requires frames with matching shapes')
        if not active[index]:
            if depth_override is not None and (isinstance(source, source_frames.ProcessedFrame) or (source.ndim == 3 and source.shape[2] == 4)):
                source_frames.resolve_frame(source, should_cancel=cancelled)
            else:
                source_frames.validate_frame_source(source)
            return None
        from core.frame_resolution_cache import skip_store_if_unretained
        store_ctx = skip_store_if_unretained(
            frames, force=bool(resident_flag and device_ingest is not None and device_ingest.passthrough),
        )
        with source_frames.without_source_cache_growth(), store_ctx:
            if resident_flag and device_ingest is not None and device_ingest.passthrough and source.dtype in (np.uint8, np.uint16):
                from core._device_ingest_handoff import (
                    lanczos_source_row_span, raw_source_pixels, raw_source_pixels_band, raw_source_shape,
                )
                if (can_gpu_band and index > 0 and spans is not None
                        and device_ingest.interpolation == 'lanczos'
                        and (device_epilogue is None or device_epilogue.base_frame_index != index)):
                    y0, y1 = spans[index]
                    if 0 < y1 - y0 < shape[0] * 0.85:
                        raw_sh = raw_source_shape(source) or source.shape[:2]
                        src_span = lanczos_source_row_span(
                            device_ingest.matrix(index), y0, y1, shape[1], raw_sh[0])
                        if src_span is not None:
                            src_y0, src_y1 = src_span
                            pixels = raw_source_pixels_band(source, src_y0, src_y1, should_cancel=cancelled)
                            if pixels is not None:
                                return pixels, 256 if pixels.dtype == np.uint8 else 1, (y0, y1, src_y0, int(raw_sh[0]))
                pixels = raw_source_pixels(source, should_cancel=cancelled)
                if pixels is not None:
                    return pixels, 256 if pixels.dtype == np.uint8 else 1, None
            if (resident_flag and can_gpu_band and index > 0 and spans is not None and device_ingest is None
                    and img_resize is None and source.dtype in (np.uint8, np.uint16)):
                y0, y1 = spans[index]
                if 0 < y1 - y0 < shape[0] * 0.85:
                    if _band_frame_resolvable(source):
                        pixels = source_frames.resolve_region(source, 0, y0, shape[1], y1 - y0,
                                                              should_cancel=cancelled)
                        if pixels is not None and pixels.shape[:2] == (y1 - y0, shape[1]):
                            return pixels, 256 if pixels.dtype == np.uint8 else 1, (y0, y1)
                    pixels = source_frames.resolve_frame(source, should_cancel=cancelled)
                    if pixels.shape == shape:
                        sub = pixels[y0:y1]
                        if (not source_frames.is_direct_rgb_tiff(source)
                                and not isinstance(getattr(pixels, 'base', None), np.memmap)
                                and (y1 - y0) * 4 < shape[0] and sub.flags.c_contiguous):
                            sub = np.array(sub, copy=True, order='C')
                        return sub, 256 if sub.dtype == np.uint8 else 1, (y0, y1)
            if index and gpu is None and img_resize is None:
                if spans is not None and source.dtype in (np.uint8, np.uint16):
                    y0, y1 = spans[index]
                    if 0 < y1 - y0 < shape[0] * 0.75 and _band_frame_resolvable(source):
                        base = (y0 // _MERGE_TILE) * _MERGE_TILE
                        stop = min(shape[0], ((y1 + _MERGE_TILE - 1) // _MERGE_TILE) * _MERGE_TILE)
                        if stop - base < shape[0]:
                            pixels = source_frames.resolve_region(source, 0, base, shape[1], stop - base,
                                                                  should_cancel=cancelled)
                            if pixels is not None and pixels.shape[:2] == (stop - base, shape[1]):
                                return pixels, 256 if pixels.dtype == np.uint8 else 1, (base, stop)
                if tiles is not None:
                    pixels = source_frames.resolve_active_tiles(source, tiles[:, :, index], _MERGE_TILE, cancelled)
                    if pixels is not None:
                        return pixels, 256 if pixels.dtype == np.uint8 else 1, None
            frame, source_scale = _source_codes(source, img_resize, cancelled)
        if frame.shape != shape:
            raise ValueError('OpenFocus B requires frames with matching shapes')
        return frame, source_scale, None

    def merge_sources(resident_flag, result, depth):
        nonlocal gpu, merge_progress
        host_budget = min(memory_budget_bytes(), resource_policy.ram_ceiling(resource_policy.probe_memory()))
        samples = prod(shape)
        if resident_flag and device_ingest is not None and device_ingest.passthrough and img_resize is None:
            from core._device_ingest_handoff import passthrough_source_bytes
            per_slot = max(passthrough_source_bytes(f) for f in frames)
        else:
            per_slot = max(
                source_frames.frame_resolution_bytes(f, metadata_only=True)
                + (2 * f.nbytes if img_resize is None and f.dtype in (np.uint8, np.uint16) else 8 * (f.size + samples))
                for f in frames)
        if resident_flag:
            fixed_host = per_slot * (2 if getattr(gpu, '_merge_ping_pong', False) else 1) + getattr(gpu, '_merge_unified_bytes', 0) + (result.nbytes if result is not None else 0)
            slots = _frame_prefetch.prefetch_window(host_budget, fixed_host, per_slot, count, thread_count=thread_count)
        else:
            fixed_host = per_slot + (result.nbytes if result is not None else 0) + (depth.nbytes if depth is not None else 0) + (tiles.nbytes if tiles is not None else 0)
            slots = _frame_prefetch.prefetch_window(host_budget, fixed_host, per_slot, count, max_slots=3 if per_slot <= 1024 ** 3 else 2, thread_count=thread_count)
        if slots and gpu is None and _frame_prefetch._row_parallel_warp(frames):
            slots = 0
        prepare_for_pass = lambda i, s, c: prepare_merge_source(i, s, c, resident_flag=resident_flag)
        prepared_iter = _iter_active_merge_sources(frames, active, slots, prepare_for_pass, thread_count, should_cancel)
        try:
            for index, prepared in prepared_iter:
                _check_cancel(should_cancel)
                if prepared is not None:
                    frame, source_scale, band = prepared
                    try:
                        if resident_flag:
                            try:
                                if band is not None:
                                    gpu.resident_frame_band(frame, index, count, source_scale, band)
                                else:
                                    gpu.resident_frame(frame, index, count, source_scale)
                            except GpuError as exc:
                                return exc
                        elif band is not None:
                            base, stop = band
                            rows = stop - base
                            band_tiles = None if tiles is None else tiles[
                                base // _MERGE_TILE:
                                min(tiles.shape[0], (base + rows + _MERGE_TILE - 1) // _MERGE_TILE), :, index]
                            with frame_region(frame) as pixels:
                                gpu = _merge_codes(result[base:stop], pixels, depth[base:stop], index, count,
                                                   should_cancel, source_scale=source_scale, gpu=None,
                                                   tiles=band_tiles)
                            del pixels
                        else:
                            with frame_region(frame) as pixels:
                                gpu = _merge_codes(result, pixels, depth, index, count, should_cancel,
                                                   source_scale=source_scale, gpu=gpu,
                                                   tiles=None if tiles is None else tiles[:, :, index],
                                                   row_span=None if gpu is not None or spans is None
                                                   else spans[index])
                            del pixels
                    finally:
                        del frame, prepared
                if live_preview is not None:
                    emitted = False
                    if live_preview.ready() and live_preview.publishes_rgb:
                        sample = gpu.preview_sample() if resident_flag else result
                        emitted = live_preview.show_rgb(sample, index, count) if sample is not None else False
                    if not emitted:
                        live_preview.show_blend(depth, index, count)
                current = activity_steps + index + 1
                if progress_callback is not None and current > merge_progress:
                    progress_callback(current, total)
                    merge_progress = current
        finally:
            prepared_iter.close()
        return None

    resident, failure = False, None
    if gpu is not None:
        try:
            resident = gpu.begin_merge(depth, shape, should_cancel)
        except GpuError as exc:
            if getattr(device_ingest, 'is_streaming', False):
                raise
            gpu.failed = True
            log_fallback(exc)
            gpu = None
    if resident:
        try:
            from fusion_methods._openfocus_gpu import Merge as _GpuMerge
            active = _active_sources(depth, count, should_cancel)
            can_gpu_band = (
                img_resize is None and count >= 2
                and hasattr(gpu, 'resident_frame_band')
                and 'resident_frame' not in getattr(gpu, '__dict__', {})
                and getattr(_GpuMerge, 'resident_frame', None) is not None
                and getattr(type(gpu), 'resident_frame', None) is getattr(_GpuMerge, 'resident_frame', None)
                and (device_ingest is None or (
                    device_ingest.passthrough and device_ingest.interpolation == 'lanczos'))
            )
            if can_gpu_band:
                spans = _active_row_spans(depth, count, should_cancel)
            source_frames.SOURCE_CACHE.clear()
            direct_u8 = is_8bit and hasattr(gpu, 'finish_merge_u8')
            device_epi = (
                device_epilogue is not None and gpu is not None
                and getattr(gpu, 'device_epilogue', None) is device_epilogue
                and (device_epilogue.base_frame_index is None
                     or bool(active[device_epilogue.base_frame_index]))
            )
            if not direct_u8 and not device_epi:
                result = create_frame(shape, np.uint16)
            if (failure := merge_sources(True, result, depth)) is None:
                try:
                    if device_epi:
                        output = create_frame(shape, np.dtype(device_epilogue.out_dtype))
                        gpu.finish_merge_device(output)
                    elif direct_u8:
                        output = create_frame(shape, np.uint8)
                        gpu.finish_merge_u8(output)
                    else:
                        gpu.finish_merge(result)
                except GpuError as exc:
                    output, failure = None, exc
        finally:
            gpu.end_merge()
        if failure is not None:
            if getattr(device_ingest, 'is_streaming', False):
                raise failure
            gpu.failed = True
            log_fallback(failure)
            gpu = None
    if not resident or failure is not None:
        can_gpu_band, gpu = False, None  # Resident merge did not fit VRAM; avoid blocking per-band GPU round-trips.
        if getattr(device_ingest, 'is_streaming', False):
            raise GpuError('OpenFocus B streaming device ingest requires GPU-resident merge')
        bands, columns = ((side + _MERGE_TILE - 1) // _MERGE_TILE for side in depth.shape)
        tiles = np.zeros((bands, columns, count), dtype=bool) if bands * columns * count <= _MAX_MERGE_MASK_BYTES else None
        active = _active_sources(depth, count, should_cancel, tiles=tiles)
        if tiles is not None and depth.dtype == np.uint16:
            spans = _tile_row_spans(tiles, int(depth.shape[0]))
        else:
            spans = _active_row_spans(depth, count, should_cancel)
        source_frames.SOURCE_CACHE.clear()
        if result is None:
            result = create_frame(shape, np.uint16)
        merge_sources(False, result, depth)
    if focus_callback is not None:
        focus_callback(depth, (65535 // (count - 1)) * (count - 1))
    del depth
    source_frames.SOURCE_CACHE.clear()
    _check_cancel(should_cancel)
    if output is None:
        output = _output_codes(result, frames, should_cancel)
    del result
    if progress_callback is not None:
        progress_callback(total, total)
    _check_cancel(should_cancel)
    if device_callback is not None:
        from fusion_methods._openfocus_gpu import device_status
        device_callback(device_status(gpu_state))
    return output

def _pyramid_levels(height, width):
    levels = [(height, width)]
    while True:
        next_level = ((height + 1) // 2, (width + 1) // 2)
        if min(next_level) < 8 and (len(levels) > 1 or next_level == levels[-1]):
            return levels
        levels.append(next_level)
        height, width = next_level

@execution_job
def openfocus_c_impl(input_source, img_resize=None, thread_count: int = None, blend_smoothing: float = 2.4,
                     should_cancel=None, progress_callback=None, use_gpu: bool = True,
                     device_callback=None, focus_callback=None, *, live_preview=None,
                     device_ingest=None, device_epilogue=None):
    """Fuse source frames using a streaming weighted detail pyramid."""
    from core import source_frames
    frames, shape = _inputs(input_source, img_resize, should_cancel)
    configure_rows(frames, img_resize, 'openfocus_c', thread_count, should_cancel)
    smoothing = 2.4 if blend_smoothing is None else float(blend_smoothing)
    progress_callback = monotonic_progress(progress_callback)
    try:
        if use_gpu:
            from fusion_methods._openfocus_gpu_c import GpuC
            extra = {}
            if device_ingest is not None:
                extra['device_ingest'] = device_ingest
            if device_epilogue is not None:
                extra['device_epilogue'] = device_epilogue
            if live_preview is not None:
                extra['live_preview'] = live_preview
            if (result := try_gpu_fuse(
                    GpuC, frames, shape, img_resize, smoothing * (5.0 / 3.0),
                    should_cancel, progress_callback, focus_callback,
                    device_callback=device_callback, fallback_logger=__name__,
                    fallback_label='OpenFocus C', fallback_shape=shape, **extra)) is not None:
                return result
        from fusion_methods._gpu_ingest_helper import require_streaming_device_path
        require_streaming_device_path(device_ingest, False, 'OpenFocus C')
        from fusion_methods._openfocus_pyramid import fuse_pyramid
        result = fuse_pyramid(frames, shape, img_resize, smoothing * (5.0 / 3.0),
                              should_cancel, progress_callback, focus_callback, live_preview=live_preview)
        if device_callback is not None:
            device_callback('CPU')
        return result
    finally:
        source_frames.SOURCE_CACHE.clear()
