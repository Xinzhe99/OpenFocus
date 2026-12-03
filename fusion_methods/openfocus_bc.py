"""Bounded OpenFocus B depth fusion and C weighted-pyramid fusion."""
import numpy as np

from fusion_methods.openfocus_depth import depth_map, _validate_feather
from core.frame_storage import create_transient_frame as create_frame
from core.frame_storage import frame_region
from fusion_methods._openfocus_execution import (
    execution_job, configure_rows, run_bands,
)

_MERGE_TILE = 128
_MAX_MERGE_MASK_BYTES = 4 * 1024 * 1024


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
        step = 65535 // max(1, len(frames) - 1)
        return np.rint(depth.astype(np.float64) * step).astype(np.int64)
    return depth


def _source_codes(source, img_resize, should_cancel):
    """Borrow native samples; allocate code planes only at the legacy boundary."""
    from core.source_frames import resolve_frame
    from fusion_methods.openfocus_ab import _check_cancel
    from fusion_methods._openfocus_pixels import frame_codes
    _check_cancel(should_cancel)
    frame = resolve_frame(source, should_cancel=should_cancel)
    _check_cancel(should_cancel)
    if img_resize is None and frame.dtype in (np.uint8, np.uint16):
        return frame, 256 if frame.dtype == np.uint8 else 1
    return frame_codes(frame, img_resize, should_cancel), 1


def _as_nd(arr):
    return None if arr is None else (arr if type(arr) is np.ndarray else arr.view(np.ndarray))


def _merge_codes(accumulator, current, depth, index, count, should_cancel,
                 *, source_scale=1, gpu=None, tiles=None):
    """Ordered MergeWeighted bands, skipping inactive samples before color reads."""
    import sys
    from fusion_methods.openfocus_ab import _check_cancel
    step = 65535 // max(1, count - 1)
    first = index == 0
    if gpu is not None:
        from fusion_methods._openfocus_kernels import merge_rows
        from fusion_methods._openfocus_gpu import GpuError, log_fallback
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
            merge_rows(accumulator, current, depth, index, step, start, stop,
                       source_scale, first, False)
        return gpu

    km = sys.modules.get('fusion_methods._openfocus_kernels')
    dm = sys.modules.get('fusion_methods._openfocus_depth_rows')
    hooks_default = (
        (km is None or km.merge_rows is getattr(km, '_DEFAULT_MERGE_ROWS', None))
        and (dm is None or dm.merge_active_rows is getattr(dm, '_DEFAULT_MERGE_ACTIVE_ROWS', None))
    )
    if (hooks_default and accumulator.dtype == np.uint16
            and current.dtype in (np.uint8, np.uint16)
            and depth.dtype == np.uint16 and depth.strides[1] == 2):
        from core._native import load_native
        native = load_native()
        if native is not None and hasattr(native, 'of_b_merge_frame_parallel'):
            from fusion_methods._openfocus_execution import _current
            job = _current.get()
            n_threads = job.workers if (job is not None and job.row_mode) else 1
            ft_u8 = None
            if tiles is not None and not first:
                ft = np.ascontiguousarray(tiles, dtype=np.bool_)
                ft_u8 = ft.view(np.uint8)
            _check_cancel(should_cancel)
            native.of_b_merge_frame_parallel(
                _as_nd(accumulator), _as_nd(current), _as_nd(depth),
                int(index), int(step), int(source_scale), bool(first),
                ft_u8, int(_MERGE_TILE), max(1, int(n_threads)),
            )
            _check_cancel(should_cancel)
            return None

    from fusion_methods._openfocus_kernels import merge_rows
    if tiles is not None and not first:
        from fusion_methods._openfocus_depth_rows import merge_active_rows

        def merge_tiles(start, stop):
            _check_cancel(should_cancel)
            merge_active_rows(accumulator[start:stop], current[start:stop], depth[start:stop],
                              index, step, source_scale, tiles[start // _MERGE_TILE], _MERGE_TILE)

        run_bands(current.shape[0], _MERGE_TILE, merge_tiles)
        return None
    def merge(start, stop):
        _check_cancel(should_cancel)
        merge_rows(accumulator, current, depth, index, step, start, stop,
                   source_scale, first, False)
    run_bands(current.shape[0], 128, merge)
    return None



def _output_codes(codes, frames, should_cancel, *, source_scale=1):
    import sys
    from fusion_methods.openfocus_ab import _check_cancel
    is_8bit = all(frame.dtype == np.uint8 for frame in frames)
    output = create_frame(codes.shape, np.uint8 if is_8bit else np.float32)
    if codes.dtype == np.uint16 and source_scale == 1:
        km = sys.modules.get('fusion_methods._openfocus_kernels')
        hooks_default = (
            km is None
            or (km.output_u16_to_f32_rows is getattr(km, '_DEFAULT_OUTPUT_U16_TO_F32_ROWS', None)
                and km.output_u16_to_u8_rows is getattr(km, '_DEFAULT_OUTPUT_U16_TO_U8_ROWS', None))
        )
        if hooks_default and (codes.ndim != 2 or (codes.strides[1] == 2 and output.strides[1] == output.itemsize)):
            from core._native import load_native
            native = load_native()
            if native is not None and hasattr(native, 'of_output_codes_parallel'):
                from fusion_methods._openfocus_execution import _current
                job = _current.get()
                n_threads = job.workers if (job is not None and job.row_mode) else 1
                _check_cancel(should_cancel)
                native.of_output_codes_parallel(
                    _as_nd(codes), _as_nd(output), bool(is_8bit), False,
                    float(np.float32(255.0 / 65535.0)), max(1, int(n_threads)),
                )
                _check_cancel(should_cancel)
                return output
        if not is_8bit:
            from fusion_methods._openfocus_kernels import output_u16_to_f32_rows
            factor = np.float32(255.0 / 65535.0)

            def convert_fast(start, stop):
                _check_cancel(should_cancel)
                output_u16_to_f32_rows(codes, output, start, stop, factor)

            run_bands(codes.shape[0], 128, convert_fast)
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
    run_bands(codes.shape[0], 128, convert,
              scratch_bytes=min(128, codes.shape[0]) * int(np.prod(codes.shape[1:])) * 8)
    return output




def _active_sources(depth, count, should_cancel, *, tiles=None):
    """Reject whole sources before decoding when no code band uses them."""
    import sys
    import threading
    from fusion_methods.openfocus_ab import _check_cancel
    active = np.zeros(count, dtype=bool)
    active[0] = True  # The first merge initializes every output sample.
    step = 65535 // (count - 1)
    km = sys.modules.get('fusion_methods._openfocus_kernels')
    hooks_default = (km is None or km.active_source_rows is getattr(km, '_DEFAULT_ACTIVE_SOURCE_ROWS', None))
    if (hooks_default and depth.dtype == np.uint16 and depth.strides[1] == 2
            and (tiles is None or (tiles.dtype == np.bool_ and tiles.flags.c_contiguous))):
        from core._native import load_native
        native = load_native()
        if native is not None and hasattr(native, 'of_b_active_sources_parallel'):
            from fusion_methods._openfocus_execution import _current
            job = _current.get()
            n_threads = job.workers if (job is not None and job.row_mode) else 1
            _check_cancel(should_cancel)
            native.of_b_active_sources_parallel(
                _as_nd(depth), int(step), _as_nd(active.view(np.uint8)),
                None if tiles is None else _as_nd(tiles.view(np.uint8)),
                int(_MERGE_TILE), max(1, int(n_threads)),
            )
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
                tile = depth[start:stop, left:left + _MERGE_TILE]
                active_source_rows(tile, step, tiles[start // _MERGE_TILE, col], 0, stop - start)

        run_bands(depth.shape[0], _MERGE_TILE, mark)
        active |= tiles.any(axis=(0, 1))
    return active


class _DepthProxyList(list):
    """List of half-res depth proxies carrying an optional sliding prefetcher."""

    def __init__(self, items, prefetcher=None):
        super().__init__(items)
        self._prefetcher = prefetcher

    def start(self) -> None:
        if self._prefetcher is not None:
            self._prefetcher.start()

    def close(self) -> None:
        if self._prefetcher is not None:
            self._prefetcher.close()


def _depth_proxy_frames(frames, shape, should_cancel, thread_count=None):
    """Build half-resolution uint16 luma proxies for RAW OpenFocus B depth maps."""
    if min(shape[:2]) < 256:
        return None
    from core import frame_resolution_cache as _frc
    from core.multi_focus_fusion import _SlidingRawPrefetcher, memory_budget_bytes
    from core.raw_proxy import (
        apply_proxy_geometry_ops,
        decode_raw_luma_proxy,
        decode_raw_rgb_proxy,
        estimate_raw_proxy_decode_bytes,
        unwrap_raw_geometry_chain,
    )
    from core.resource_policy import ResourceLimitError, require_memory
    from core.source_frames import ProcessedFrame, _matched_strip
    from utils.image_utils import _exposure_gain_for_means, _exposure_mean, apply_exposure_gain

    scope = _frc.current()
    chains = []
    for frame in frames:
        if isinstance(frame, np.ndarray):
            return None
        if (scope is not None and scope.get(frame, should_cancel=should_cancel) is not None) or (
            hasattr(frame, 'cached_pixels') and frame.cached_pixels() is not None
        ):
            return None
        chain = unwrap_raw_geometry_chain(frame)
        if chain is None:
            return None
        chains.append(chain)

    half_h, half_w = max(1, shape[0] // 2), max(1, shape[1] // 2)
    dummy = np.empty((0,), dtype=np.uint16)
    inner_frames = []

    for frame, (root_source, ops) in zip(frames, chains):
        def _resolve_proxy(_unused, *, _frame=frame, _root=root_source, _ops=ops):
            import cv2
            from fusion_methods._openfocus_pixels import frame_gray_codes

            exp_idx = next((i for i, (kind, _p, _s) in enumerate(_ops) if kind == 'exposure'), None)
            if exp_idx is not None:
                _kind, proc, _out_shape = _ops[exp_idx]
                rgb = decode_raw_rgb_proxy(_root, half_w, dtype=_root.dtype, should_cancel=should_cancel)
                if rgb is None:
                    return None
                pre_ops = _ops[:exp_idx]
                post_ops = _ops[exp_idx + 1:]
                cur = apply_proxy_geometry_ops(rgb, _root.shape, pre_ops, should_cancel=should_cancel)
                if cur is None:
                    return None
                gain = proc.gain
                if gain is None:
                    mean = _exposure_mean(
                        cur, should_cancel, normalize_uint16=True,
                        match_rgb=isinstance(proc.target, tuple),
                    )
                    gain = _exposure_gain_for_means(mean, proc.target)
                if gain != 1.0:
                    adjust = _matched_strip if proc.target is not None else apply_exposure_gain
                    cur = adjust(cur, gain)
                if post_ops:
                    cur = apply_proxy_geometry_ops(cur, _ops[exp_idx][2], post_ops, should_cancel=should_cancel)
                    if cur is None:
                        return None
                gray = frame_gray_codes(cur, None, should_cancel, depth_color=True)
            else:
                luma = decode_raw_luma_proxy(_root, half_w, dtype=np.uint16, should_cancel=should_cancel)
                if luma is None:
                    return None
                cur = apply_proxy_geometry_ops(luma, _root.shape, _ops, should_cancel=should_cancel)
                if cur is None:
                    return None
                gray = cur if cur.dtype == np.uint16 else (cur.astype(np.uint16) << 8)

            if gray.shape != (half_h, half_w):
                gray = cv2.resize(gray, (half_w, half_h), interpolation=cv2.INTER_AREA)
            return np.ascontiguousarray(gray, dtype=np.uint16)

        def _make_processor(resolver=_resolve_proxy, orig=frame):
            def _run(_unused):
                out = resolver(None)
                if out is not None:
                    return out
                # Rare fallback if proxy decode fails on disk.
                import cv2
                from core.source_frames import resolve_frame, without_source_cache_growth
                from fusion_methods._openfocus_pixels import frame_gray_codes
                with without_source_cache_growth():
                    full = resolve_frame(orig, should_cancel=should_cancel)
                gray = frame_gray_codes(full, None, should_cancel, depth_color=True)
                del full
                return cv2.resize(gray, (half_w, half_h), interpolation=cv2.INTER_AREA)
            return _run

        inner_frames.append(ProcessedFrame(
            source=dummy,
            processor=_make_processor(),
            shape=(half_h, half_w),
            dtype=np.dtype(np.uint16),
            should_cancel=should_cancel,
            scratch_bytes=half_h * half_w * 8,
            store_source=False,
        ))

    if len(inner_frames) < 2 or thread_count == 1:
        return _DepthProxyList(inner_frames)

    budget = memory_budget_bytes()
    per_proxy_bytes = max(1, half_h * half_w * 8)
    decode_workspace = max(
        (
            estimate_raw_proxy_decode_bytes(
                root_source,
                half_w,
                is_luma=not any(kind == 'exposure' for kind, _p, _s in ops),
            )
            for root_source, ops in chains
        ),
        default=per_proxy_bytes,
    )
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

    targets = list(enumerate(inner_frames))
    prefetcher = _SlidingRawPrefetcher(
        targets, depth, should_cancel, omp_workers=depth,
    )
    wrapped = []
    for idx, inner in enumerate(inner_frames):
        def _take_proxy(_unused, *, _i=idx, _orig=inner):
            return prefetcher.take(_i, _orig)

        wrapped.append(ProcessedFrame(
            source=dummy,
            processor=_take_proxy,
            shape=(half_h, half_w),
            dtype=np.dtype(np.uint16),
            should_cancel=should_cancel,
            scratch_bytes=per_proxy_bytes,
            store_source=False,
        ))
    return _DepthProxyList(wrapped, prefetcher=prefetcher)


@execution_job
def openfocus_b_impl(input_source, img_resize=None, kernel_size: int = 17,
                     thread_count: int = None, depth_smoothing: float = 1.44,
                     should_cancel=None, depth_override=None, progress_callback=None,
                     *, feather: int = 0, use_gpu: bool = True,
                     device_callback=None, focus_callback=None, live_preview=None,
                     _depth_override_is_codes=False):
    """Fuse source codes, optionally accelerating ordered merge on an OpenCL GPU."""
    _validate_feather(feather)
    from core import source_frames
    from fusion_methods.openfocus_ab import _check_cancel
    frames, shape = _inputs(input_source, img_resize, should_cancel)
    configure_rows(frames, img_resize, 'openfocus_b', thread_count, should_cancel)
    smoothing = 1.44 if depth_smoothing is None else float(depth_smoothing)
    count = len(frames)
    activity_steps = count if depth_override is None else 0
    total = activity_steps + count + 1
    if progress_callback is not None:
        progress_callback(0, total)
    _check_cancel(should_cancel)
    gpu = None
    if use_gpu:
        from fusion_methods._openfocus_gpu import Merge, GpuError, log_fallback
        try:
            gpu = Merge(shape[1], 1 if len(shape) == 2 else shape[2])
        except GpuError as exc:
            log_fallback(exc)
    gpu_state = gpu
    def depth_progress(index, _total):
        if progress_callback is not None:
            progress_callback(index + 1, total)
    depth_proxies = (
        _depth_proxy_frames(frames, shape, should_cancel, thread_count=thread_count)
        if depth_override is None and img_resize is None
        else None
    )
    if depth_proxies is not None:
        from fusion_methods._openfocus_resample import expand_depth
        try:
            depth_proxies.start()
            half_depth = _depth(depth_proxies, depth_proxies[0].shape, None, kernel_size,
                                smoothing * (5.0 / 1.2), should_cancel, None,
                                thread_count, depth_progress, return_codes=True,
                                half_resolution=False, preserve_detail=False, feather=feather,
                                use_gpu=use_gpu, gpu=None, live_preview=live_preview,
                                depth_override_is_codes=False)
            depth = expand_depth(half_depth, shape[:2], should_cancel)
            del half_depth
        finally:
            depth_proxies.close()
            del depth_proxies
    else:
        depth = _depth(frames, shape, img_resize, kernel_size,
                       smoothing * (5.0 / 1.2), should_cancel, depth_override,
                       thread_count, depth_progress, return_codes=True,
                       half_resolution=True, preserve_detail=True, feather=feather,
                       use_gpu=use_gpu, gpu=gpu, live_preview=live_preview,
                       depth_override_is_codes=_depth_override_is_codes)
    if gpu is not None and gpu.failed:
        gpu = None
    is_8bit = all(frame.dtype == np.uint8 for frame in frames)
    active = tiles = None
    result = output = None
    merge_progress = activity_steps
    def merge_sources(resident_flag):
        nonlocal gpu, merge_progress
        from math import prod
        from core import resource_policy
        from core.multi_focus_fusion import memory_budget_bytes
        from fusion_methods._openfocus_gpu import _prefetch_window

        host_budget = min(memory_budget_bytes(),
                          resource_policy.ram_ceiling(resource_policy.probe_memory()))
        samples = prod(shape)
        per_slot = max(
            source_frames.frame_resolution_bytes(frame, metadata_only=True)
            + (2 * frame.nbytes if img_resize is None and frame.dtype in (np.uint8, np.uint16)
               else 8 * (frame.size + samples))
            for frame in frames
        )

        def prepare_merge_source(index, source, cancelled):
            _check_cancel(cancelled)
            if img_resize is None and source.shape != shape:
                raise ValueError('OpenFocus B requires frames with matching shapes')
            if not active[index]:
                if depth_override is not None and (
                        isinstance(source, source_frames.ProcessedFrame)
                        or (source.ndim == 3 and source.shape[2] == 4)):
                    source_frames.resolve_frame(source, should_cancel=cancelled)
                else:
                    source_frames.validate_frame_source(source)
                return None
            with source_frames.without_source_cache_growth():
                frame, source_scale = _source_codes(source, img_resize, cancelled)
            if frame.shape != shape:
                raise ValueError('OpenFocus B requires frames with matching shapes')
            return frame, source_scale

        def _iter_active_sources(max_slots: int):
            from collections import deque
            import concurrent.futures
            import contextvars
            import threading
            from core.raw_proxy import raw_decode_openmp_scope
            from core.registration import carry_warp_accelerator, deferred_alignment_pipeline
            from fusion_methods._openfocus_execution import _current
            from fusion_methods._openfocus_gpu import _read_ahead_item

            total_frames = len(frames)
            if total_frames == 0:
                return
            next_hint = 0

            def hint_next(idx: int) -> None:
                nonlocal next_hint
                if next_hint > idx:
                    return
                next_hint = idx + 1
                while next_hint < total_frames and not active[next_hint]:
                    next_hint += 1
                _read_ahead_item(frames, next_hint)

            job = _current.get() if max_slots > 0 else None
            effective_slots = (
                0 if (job is not None and job.thread_count == 1) or thread_count == 1
                else max(0, min(int(max_slots), total_frames - 1))
            )
            allow_omp = thread_count != 1 and (job is None or job.thread_count != 1)

            def prepare_bounded(idx: int, source, cancelled, pool_workers: int):
                if active[idx] and allow_omp:
                    with raw_decode_openmp_scope(pool_workers):
                        return prepare_merge_source(idx, source, cancelled)
                return prepare_merge_source(idx, source, cancelled)

            if effective_slots <= 0 or total_frames < 2:
                for idx, item in enumerate(frames):
                    _check_cancel(should_cancel)
                    prepared_item = prepare_bounded(idx, item, should_cancel, 1)
                    _check_cancel(should_cancel)
                    hint_next(idx)
                    yield idx, prepared_item
                    del prepared_item
                return

            stop = threading.Event()

            def cancelled() -> bool:
                return stop.is_set() or (should_cancel is not None and should_cancel())

            _check_cancel(should_cancel)
            workers = max(1, min(effective_slots, 3))
            with deferred_alignment_pipeline() as timing_pipeline:
                wrapped_prepare = timing_pipeline.wrap_producer(
                    carry_warp_accelerator(
                        lambda idx, src, fn: prepare_bounded(idx, src, fn, workers)
                    )
                )

                def submit_wrapped(pool, idx: int):
                    ctx = contextvars.copy_context()
                    return pool.submit(ctx.run, wrapped_prepare, idx, frames[idx], cancelled)

                with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
                    pending = deque()
                    next_submit = 0
                    try:
                        while next_submit < min(effective_slots, total_frames):
                            pending.append(submit_wrapped(pool, next_submit))
                            next_submit += 1
                        for idx in range(total_frames):
                            future = pending[0]
                            while not future.done():
                                _check_cancel(should_cancel)
                                with timing_pipeline.wait_scope():
                                    concurrent.futures.wait((future,), timeout=0.05)
                            _check_cancel(should_cancel)
                            pending.popleft()
                            prepared_item = future.result()
                            hint_next(idx)
                            while next_submit < total_frames and len(pending) < effective_slots:
                                pending.append(submit_wrapped(pool, next_submit))
                                next_submit += 1
                            yield idx, prepared_item
                            del prepared_item
                    finally:
                        stop.set()
                        for future in pending:
                            future.cancel()

        if resident_flag:
            # Charge the current decode and any other upload still holding its host buffer.
            fixed_host = per_slot * (2 if getattr(gpu, '_merge_ping_pong', False) else 1)
            fixed_host += getattr(gpu, '_merge_unified_bytes', 0)
            if result is not None:
                fixed_host += result.nbytes
            slots = _prefetch_window(
                host_budget, fixed_host, per_slot, count, thread_count=thread_count,
            )
            prepared_iter = _iter_active_sources(slots)
            try:
                for index, prepared in prepared_iter:
                    _check_cancel(should_cancel)
                    if prepared is not None:
                        frame, source_scale = prepared
                        try:
                            gpu.resident_frame(frame, index, count, source_scale)
                        except GpuError as exc:
                            return exc
                        finally:
                            del frame, prepared
                    if live_preview is not None:
                        live_preview.show_blend(depth, index, count)
                    current = activity_steps + index + 1
                    if progress_callback is not None and current > merge_progress:
                        progress_callback(current, total)
                        merge_progress = current
            finally:
                prepared_iter.close()
            return None

        fixed_host = per_slot
        if result is not None:
            fixed_host += result.nbytes
        if depth is not None:
            fixed_host += depth.nbytes
        if tiles is not None:
            fixed_host += tiles.nbytes
        slots = _prefetch_window(
            host_budget, fixed_host, per_slot, count,
            max_slots=3 if per_slot <= 1024 * 1024 * 1024 else 2,
            thread_count=thread_count,
        )
        prepared_iter = _iter_active_sources(slots)
        try:
            for index, prepared in prepared_iter:
                _check_cancel(should_cancel)
                if prepared is not None:
                    frame, source_scale = prepared
                    try:
                        with frame_region(frame) as pixels:
                            gpu = _merge_codes(result, pixels, depth, index, count, should_cancel,
                                               source_scale=source_scale, gpu=gpu,
                                               tiles=None if tiles is None else tiles[:, :, index])
                    finally:
                        del frame, prepared
                if live_preview is not None:
                    live_preview.show_blend(depth, index, count)
                current = activity_steps + index + 1
                if progress_callback is not None and current > merge_progress:
                    progress_callback(current, total)
                    merge_progress = current
        finally:
            prepared_iter.close()
        return None

    resident = False
    failure = None
    if gpu is not None:
        try:
            resident = gpu.begin_merge(depth, shape, should_cancel)
        except GpuError as exc:
            gpu.failed = True
            log_fallback(exc)
            gpu = None
    if resident:
        try:
            active = _active_sources(depth, count, should_cancel)
            source_frames.SOURCE_CACHE.clear()
            direct_u8 = is_8bit and hasattr(gpu, 'finish_merge_u8')
            if not direct_u8:
                result = create_frame(shape, np.uint16)
            failure = merge_sources(True)
            if failure is None:
                try:
                    if direct_u8:
                        output = create_frame(shape, np.uint8)
                        gpu.finish_merge_u8(output)
                    else:
                        gpu.finish_merge(result)
                except GpuError as exc:
                    output = None
                    failure = exc
        finally:
            gpu.end_merge()
        if failure is not None:
            gpu.failed = True
            log_fallback(failure)
            gpu = None
    if not resident or failure is not None:
        bands, columns = ((side + _MERGE_TILE - 1) // _MERGE_TILE for side in depth.shape)
        # Limit the auxiliary mask for deep stacks.
        tiles = (np.zeros((bands, columns, count), dtype=bool)
                 if bands * columns * count <= _MAX_MERGE_MASK_BYTES else None)
        active = _active_sources(depth, count, should_cancel, tiles=tiles)
        source_frames.SOURCE_CACHE.clear()
        if result is None:
            result = create_frame(shape, np.uint16)
        merge_sources(False)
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
        # Thin images still need a detail level for focus selection.
        if min(next_level) < 16 and (len(levels) > 1 or next_level == levels[-1]):
            return levels
        levels.append(next_level)
        height, width = next_level


@execution_job
def openfocus_c_impl(input_source, img_resize=None, thread_count: int = None,
                     blend_smoothing: float = 2.4, should_cancel=None,
                     progress_callback=None, use_gpu: bool = True,
                     device_callback=None, focus_callback=None, *, live_preview=None):
    """Fuse source frames using a streaming weighted detail pyramid."""
    from core import source_frames

    frames, shape = _inputs(input_source, img_resize, should_cancel)
    configure_rows(frames, img_resize, 'openfocus_c', thread_count, should_cancel)
    smoothing = 2.4 if blend_smoothing is None else float(blend_smoothing)
    if progress_callback is not None:
        callback = progress_callback
        reported = -1
        def progress_callback(index, total):
            nonlocal reported
            if index > reported:
                callback(index, total)
                reported = index
    try:
        if use_gpu:
            from fusion_methods._openfocus_gpu import GpuError
            from fusion_methods._openfocus_gpu_c import GpuC
            from utils.logging_setup import get_logger

            gpu = None
            try:
                gpu = GpuC()
                args = (frames, shape, img_resize, smoothing * (5.0 / 3.0),
                        should_cancel, progress_callback, focus_callback)
                result = (gpu.fuse(*args) if live_preview is None else
                          gpu.fuse(*args, live_preview=live_preview))
            except GpuError as exc:
                cause = f': {exc.__cause__}' if exc.__cause__ is not None else ''
                get_logger(__name__).warning(
                    'OpenFocus C GPU fallback to CPU for shape=%s device=%s: %s%s',
                    shape, getattr(gpu, 'device_name', 'OpenCL'), exc, cause,
                )
            else:
                if device_callback is not None:
                    device_callback(gpu.device_name)
                return result
        from fusion_methods._openfocus_pyramid import fuse_pyramid
        result = fuse_pyramid(frames, shape, img_resize, smoothing * (5.0 / 3.0),
                              should_cancel, progress_callback, focus_callback,
                              live_preview=live_preview)
        if device_callback is not None:
            device_callback('CPU')
        return result
    finally:
        source_frames.SOURCE_CACHE.clear()
