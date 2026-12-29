"""StackMFF V3 back-end: pixel-wise source classification (soft/hard) over the stack."""
from constants import RESOURCE_PREFERENCE_DEFAULT
import numpy as np

from fusion_methods import neural_common as common

PAD_ALIGN = common.ATTENTION_PAD_ALIGN
SOFT_SIGMA = 0.5
VALID_MODES = ("soft", "hard")
_cancel = common.cancel


def _resolve_device(use_gpu):
    from fusion_methods.neural_runtime import resolve_job_device
    return resolve_job_device(use_gpu)


def normalize_mode(mode):
    """Coerce a UI/CLI value to a supported output mode."""
    mode = str(mode or 'soft').strip().lower()
    return mode if mode in VALID_MODES else 'soft'


def _forward_probabilities(batch_input, model, device, sigma, should_cancel, threads, inference_scale):
    from fusion_methods.neural_runtime import probabilities
    return probabilities(batch_input, model, device, threads, sigma, should_cancel,
                         dual_scale=inference_scale == 'dual')


def _effective_sigma(mode):
    return 0.0 if normalize_mode(mode) == 'hard' else SOFT_SIGMA


def _probabilities(batch_input, model, device, mode, should_cancel, threads, inference_scale):
    return _forward_probabilities(batch_input, model, device, _effective_sigma(mode),
                                  should_cancel, threads, inference_scale)


def _select_v3_blend_kernel(kernels, image, channels, is_hard, *, allow_strided=False):
    """Return (kernel_fn, src_array) for an already-resolved image, or (None, None)."""
    if kernels is None or not ((image.ndim == 3 and image.shape[2] == channels) or (image.ndim == 2 and channels == 1)):
        return None, None
    row_c = allow_strided and image.shape[0] > 0 and image[0].flags.c_contiguous
    if image.flags.c_contiguous or row_c:
        prefix = 'v3_scatter_hard_' if is_hard else 'v3_accumulate_soft_'
        suffix = {np.float32: 'f32', np.uint16: 'u16', np.uint8: 'u8'}.get(image.dtype.type)
        return (getattr(kernels, prefix + suffix), image) if suffix is not None else (None, None)
    if channels == 3 and (common.is_bgr_rev_contiguous(image)
                          or (allow_strided and common.is_bgr_rev_strided(image))):
        prefix = 'v3_scatter_hard_rgb_' if is_hard else 'v3_accumulate_soft_rgb_'
        suffix = {np.uint16: 'u16', np.uint8: 'u8'}.get(image.dtype.type)
        return (getattr(kernels, prefix + suffix), image[:, :, ::-1]) if suffix is not None else (None, None)
    return None, None


def _call_v3_blend_band(blend, src, row, stop, output, is_hard, probs, index, expected, selected_indices):
    img_band = src[row:stop]
    if not img_band.flags.c_contiguous:
        img_band = np.ascontiguousarray(img_band)
    src_band = img_band[:, :, None] if img_band.ndim == 2 else img_band
    if not is_hard:
        exp_band = expected[row:stop] if expected is not None else output[:, :, 0]
        blend(src_band, np.ascontiguousarray(probs[index, row:stop]), output,
              exp_band, float(index), bool(expected is not None and index))
    else:
        blend(src_band, np.ascontiguousarray(selected_indices[row:stop]), index, output)


def _raw_focus_from_probs(probs, mode, should_cancel=None):
    _cancel(should_cancel)
    n_layers, height, width = probs.shape
    if mode == 'hard':
        return np.argmax(probs, axis=0).astype(np.float32)
    expected = np.zeros((height, width), dtype=np.float32)
    for index in range(1, n_layers):
        _cancel(should_cancel)
        expected += probs[index] * np.float32(index)
    return expected


def _blend_tile(probs, frames, mode, should_cancel=None, focus_callback=None, *,
                threads=1, smoothing=0.0, _focus_only: bool = False):
    """Combine probabilities with one source frame at a time in 0-255."""
    if _focus_only and focus_callback is not None and float(smoothing or 0.0) <= 0.0:
        raw_focus = _raw_focus_from_probs(probs, mode, should_cancel)
        focus_callback(raw_focus, len(frames) - 1)
        return np.empty((0, 0, 1), dtype=np.float32)
    if float(smoothing or 0.0) > 0.0:
        from fusion_methods._stackmff_focus_cache import reconstruct_from_focus_map, smooth_focus_map
        raw_focus = _raw_focus_from_probs(probs, mode, should_cancel)
        smoothed = smooth_focus_map(raw_focus, smoothing, normalized=False, n_frames=len(frames))
        fused, out_focus = reconstruct_from_focus_map(
            frames, smoothed, mode, normalized=False, should_cancel=should_cancel, output_float32=True)
        if focus_callback is not None:
            focus_callback(out_focus, len(frames) - 1)
        return fused
    from core.frame_storage import create_transient_frame
    from core.source_frames import resolve_frame, validate_frame_source
    from fusion_methods.neural_runtime import run_neural_tasks

    _cancel(should_cancel)
    height, width = frames[0].shape[:2]
    channels = frames[0].shape[2] if frames[0].ndim == 3 else 1
    result = np.zeros((height, width, channels), dtype=np.float32)
    normalize_stack = any(frame.dtype == np.uint16 for frame in frames)
    kernels = common.load_stackmff_kernels()
    workers = common.clamp_threads(threads)
    selected_indices = expected = selected_counts = None
    if mode == 'hard':
        selected_indices = create_transient_frame((height, width), np.intp)
        n_layers = len(frames)
        scan_rows = max(1, min(height, (8 * 1024 ** 2) // max(1, n_layers * width * probs.dtype.itemsize)))
        used_native = False
        if (kernels is not None and probs.ndim == 3 and probs.dtype == np.float32
                and probs.shape == (n_layers, height, width)
                and selected_indices.flags.c_contiguous and height >= 1 and width >= 1):
            parts = (min(workers, height, max(1, (height * width) // 4096))
                     if (workers > 1 and probs.size >= 65536 and height >= 2 and height * width >= 8192) else 1)
            step = (height + parts - 1) // parts
            yranges = [(y0, min(height, y0 + step)) for y0 in range(0, height, step)]
            worker_counts = [np.zeros(n_layers, dtype=np.int64) for _ in yranges]

            def _argmax_band(item):
                idx, (y0, y1) = item
                counts = worker_counts[idx]
                for row in range(y0, y1, scan_rows):
                    _cancel(should_cancel)
                    kernels.v3_argmax_rows(probs, selected_indices, counts, row, min(y1, row + scan_rows))

            try:
                run_neural_tasks(parts, enumerate(yranges), _argmax_band) if parts > 1 else _argmax_band((0, (0, height)))
                selected_counts = sum(worker_counts[1:], worker_counts[0])
                used_native = True
            except common.StackMFFKernelUnavailable:
                kernels = None
        if not used_native:
            for row in range(0, height, scan_rows):
                _cancel(should_cancel)
                stop = min(row + scan_rows, height)
                np.argmax(probs[:, row:stop], axis=0, out=selected_indices[row:stop])
            selected_counts = np.bincount(selected_indices.ravel(), minlength=n_layers)
    elif focus_callback is not None:
        expected = create_transient_frame((height, width), np.float32)
        expected[...] = 0

    band_rows = min(height, 256, max(1, (256 * 1024) // max(1, width * channels)))
    is_hard = selected_indices is not None
    source_dtypes = ({np.float32} if normalize_stack else {frame.dtype for frame in frames}) if not is_hard else None
    row_workers = min(workers, height, max(1, (height * width) // 16384))
    if (row_workers > 1 and kernels is not None and result.flags.c_contiguous
            and height >= 2 and height * width >= 65536
            and all(isinstance(frame, np.ndarray) for frame in frames)):
        entries = []
        for index, frame in enumerate(frames):
            _cancel(should_cancel)
            if selected_counts is not None and not selected_counts[index]:
                validate_frame_source(frame)
                continue
            blend, src = _select_v3_blend_kernel(kernels, frame, channels, is_hard, allow_strided=True)
            if blend is None:
                entries = None
                break
            entries.append((index, blend, src))
        if entries is not None:
            def _blend_band(rng):
                for row in range(rng[0], rng[1], band_rows):
                    _cancel(should_cancel)
                    stop = min(row + band_rows, rng[1])
                    output = result[row:stop]
                    for index, blend, src in entries:
                        _cancel(should_cancel)
                        _call_v3_blend_band(blend, src, row, stop, output, is_hard,
                                            probs, index, expected, selected_indices)

            try:
                common.run_neural_ranges(row_workers, height, _blend_band)
            except common.StackMFFKernelUnavailable:
                result.fill(0)
                if expected is not None:
                    expected.fill(0)
                kernels = None
            else:
                _cancel(should_cancel)
                if focus_callback is not None:
                    focus_callback(selected_indices if expected is None else expected, len(frames) - 1)
                return result

    scratch = None
    for index, frame in enumerate(frames):
        _cancel(should_cancel)
        if selected_counts is not None and not selected_counts[index]:
            validate_frame_source(frame)
            continue
        image = resolve_frame(frame, should_cancel=should_cancel)
        blend, src_view = _select_v3_blend_kernel(kernels, image, channels, is_hard, allow_strided=True)
        remaining = ((0, height),)
        if blend is not None and result.flags.c_contiguous:
            def _run_frame_band(rng, blend=blend, src_view=src_view):
                y0, y1 = rng
                for row in range(y0, y1, band_rows):
                    _cancel(should_cancel)
                    stop = min(row + band_rows, y1)
                    try:
                        _call_v3_blend_band(blend, src_view, row, stop, result[row:stop], is_hard,
                                            probs, index, expected, selected_indices)
                    except common.StackMFFKernelUnavailable:
                        return row, y1
                return y1, y1

            remaining = common.run_neural_ranges(
                workers, height, _run_frame_band,
                parallel=workers > 1 and height * width >= 262144 and height >= 2,
            )
            del _run_frame_band
            if all(first == stop for first, stop in remaining):
                del blend, image, src_view
                continue
            kernels = None

        for first, last in remaining:
            for row in range(first, last, band_rows):
                _cancel(should_cancel)
                stop = min(row + band_rows, last)
                output = result[row:stop]
                source = common.working_frame(image[row:stop], normalize_stack)
                if source.ndim == 2:
                    source = source[:, :, None]
                if not is_hard:
                    if scratch is None:
                        scratch = np.empty((band_rows, width, channels),
                                           dtype=np.result_type(probs.dtype, np.float32, *source_dtypes))
                    probability = probs[index, row:stop]
                    product = scratch[:stop - row]
                    np.multiply(probability[:, :, None], source, out=product)
                    np.add(output, product, out=output)
                    if expected is not None and index:
                        np.multiply(probability, np.float32(index), out=product[:, :, 0])
                        np.add(expected[row:stop], product[:, :, 0], out=expected[row:stop])
                else:
                    np.copyto(output, source, where=(selected_indices[row:stop] == index)[:, :, None])
                del source
        del blend, src_view, image
    _cancel(should_cancel)
    if focus_callback is not None:
        focus_callback(selected_indices if expected is None else expected, len(frames) - 1)
    return result


def _validate_tiles(tiles_list):
    first = tiles_list[0]
    if not first:
        raise ValueError("Empty image list")
    shape = first[0].shape
    if len(shape) not in (2, 3) or (len(shape) == 3 and shape[2] not in (1, 3)):
        raise ValueError("Expected grayscale or BGR frames")
    if min(shape[:2]) <= 0:
        raise ValueError("Empty image dimensions")
    for tile in tiles_list:
        if len(tile) != len(first):
            raise ValueError("Inconsistent number of images in tile batch")
        if any(frame.shape != shape for frame in tile):
            raise ValueError("Inconsistent frame shapes in tile batch")


def _stage_gray(frames, should_cancel, *, threads=1):
    return common.stage_planes(frames, PAD_ALIGN, should_cancel, threads=threads, pad_luma=True)


def _prepare_inference(frames, model_path, use_gpu, thread_count=None,
                       resource_preference=RESOURCE_PREFERENCE_DEFAULT, execution_plan=None,
                       result_count=1, fixed_bytes=0):
    device = _resolve_device(use_gpu)
    return common.plan_attention_inference(
        'stackmffv3', frames, model_path, device,
        thread_count=thread_count, resource_preference=resource_preference,
        execution_plan=execution_plan, result_count=result_count, fixed_bytes=fixed_bytes)


def _stackmffv3_batch_impl(tiles_list, model_path, use_gpu, mode='soft',
                          should_cancel=None, thread_count=None,
                          resource_preference=RESOURCE_PREFERENCE_DEFAULT, execution_plan=None,
                          focus_callback=None, *, tile_plan=None, inference_scale='single', smoothing=0.0,
                          _focus_only: bool = False):
    def blend(p, f, md, sc, fc, *, threads=1):
        return _blend_tile(p, f, md, sc, fc, threads=threads, smoothing=smoothing,
                           _focus_only=_focus_only)
    return common.attention_batch_fuse(
        tiles_list, model_path, use_gpu, mode, should_cancel, thread_count,
        resource_preference, execution_plan, focus_callback, tile_plan,
        _validate_tiles, normalize_mode, _prepare_inference, _stage_gray,
        lambda b, m, d, md, sc, t: _probabilities(b, m, d, md, sc, t, inference_scale),
        blend,
    )


def _read_stack(input_source, img_resize, should_cancel=None, execution_plan=None):
    return common.read_stack(input_source, img_resize, should_cancel, execution_plan)


def _stackmffv3_impl(input_source, img_resize, model_path, use_gpu, mode='soft',
                     progress_callback=None, should_cancel=None, thread_count=None,
                     resource_preference=RESOURCE_PREFERENCE_DEFAULT, execution_plan=None,
                     focus_callback=None, *, tile_plan=None, inference_scale='single', smoothing=0.0,
                     _focus_only: bool = False):
    return common.run_whole_stack_fusion(
        input_source, img_resize, progress_callback, should_cancel, execution_plan, tile_plan,
        lambda frames: _stackmffv3_batch_impl(
            [frames], model_path, use_gpu, mode, should_cancel=should_cancel,
            thread_count=thread_count, resource_preference=resource_preference,
            execution_plan=execution_plan, focus_callback=focus_callback,
            tile_plan=tile_plan, inference_scale=inference_scale, smoothing=smoothing,
            _focus_only=_focus_only)[0],
        heavy_only=True,
    )


def model_probabilities(frames, model_path, use_gpu, sigma=0.0, should_cancel=None, thread_count=None,
                        resource_preference=RESOURCE_PREFERENCE_DEFAULT, execution_plan=None, *, inference_scale='single'):
    """Per-pixel [N,H,W] probabilities with the selected fusion inference scale."""
    return common.model_probabilities_common(
        frames, model_path, use_gpu, sigma, should_cancel, thread_count,
        resource_preference, execution_plan, _validate_tiles, _prepare_inference,
        _stage_gray, lambda b, m, d, s, sc, t: _forward_probabilities(b, m, d, s, sc, t, inference_scale),
    )
