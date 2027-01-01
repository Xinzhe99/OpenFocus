"""Lazy backend translations and execution capability hooks."""

import numpy as np

from constants import RESOURCE_PREFERENCE_DEFAULT

DEPTH_KERNEL_STARTUP_BYTES = 256 * 1024 * 1024
_V4_WHOLEFRAME_MAX_EDGE = 16384


def _frame_hw(frames, height, width):
    h, w = frames[0].shape[:2]
    return (int(height) if height is not None else h), (int(width) if width is not None else w)


def roi_guided(parameters, width, height):
    return max(96, 111 + parameters['kernel_size'] // 2), 1


def roi_dct(parameters, width, height):
    block = parameters.get('block_size', 8)
    return max(96, block * (parameters['kernel_size'] + 1)), block


def roi_dtcwt(parameters, width, height):
    grid = 2 ** parameters['N']
    return max(96, 16 * grid), grid


def roi_gfg(parameters, width, height):
    return max(96, parameters['kernel_size'] // 2 + 48), 4


def roi_neural(parameters, width, height):
    return 256, 128


def roi_openfocus_a(parameters, width, height):
    return max(96, parameters['radius'] + 2), 1


def roi_openfocus_b(parameters, width, height):
    # It picks one photo for a whole blurry area, however large that is. With edge detail it also merges as C does.
    return max(width, height), roi_openfocus_c(parameters, width, height)[1] if parameters.get('edge_detail') else 1


def roi_openfocus_c(parameters, width, height):
    return max(width, height), 2


def _openfocus_fixed(height, width, native_mul, py_mul):
    from core._native import native_available
    native = native_available()
    return native, 4 * 1024 * 1024 + min(height, 128) * width * (native_mul if native else py_mul)


def openfocus_a_resources(height, width, parameters, frames):
    native, fixed = _openfocus_fixed(height, width, 64, 120)
    return fixed + min(height * width * 24, 32 * 1024 * 1024), height * width * (12 if native else 16)


def openfocus_b_resources(height, width, parameters, frames):
    _native, fixed = _openfocus_fixed(height, width, 64, 160)
    half_planes = 6 * ((height + 1) // 2) * ((width + 1) // 2) * 2
    from fusion_methods._openfocus_background import BackgroundPick
    background = BackgroundPick.for_stack(int(frames), (height // 2, width // 2))
    edges = 0
    if parameters.get('edge_detail'):
        # After the merge: the picture of OpenFocus C, and either that merge or the tiles that compare the two.
        from fusion_methods._openfocus_edges import estimate
        edges = height * width * 24 + max(sum(openfocus_c_resources(height, width, parameters, frames)), estimate(height, width))
    blending = 0
    if background is not None and parameters.get('depth_override') is None:
        from fusion_methods._openfocus_blend import WideBlend, photo_bytes, sums_bytes
        from fusion_methods._openfocus_surfaces import FrontSurfaces
        background.surfaces = FrontSurfaces.for_stack(int(frames), (height // 2, width // 2), False)
        background.blend = WideBlend.for_stack(int(frames), (height // 2, width // 2))
        cells = background.blend.cells
        # The grids are gone when the photos are merged and blended.
        fixed += max(background.nbytes + background.surfaces.working_bytes, photo_bytes(cells))
        # Result and depth, a second depth to merge with, the smooth part that the merge shows, and the sums of the blend.
        blending = height * width * 18 + sums_bytes(cells)
    return fixed, max(height * width * 8, half_planes, edges, blending)


def openfocus_c_resources(height, width, parameters, frames):
    native, fixed = _openfocus_fixed(height, width, 48, 192)
    return fixed, height * width * (8 if native else 16)


def guided_resources(height, width, parameters, frames):
    """Guided filter: spill-backed accumulators plus a band-streamed resident window.

    The fused accumulators are scratch mappings (like the OpenFocus family), so
    resident RAM is the 512-row band window plus a bounded coefficient buffer,
    and one frame's float workspace per worker -- not the full-frame accumulator
    stack that used to push large lazy stacks into external tiling.
    """
    fixed = min(height, 512) * width * 32 + min(height * width * 8, 64 * 1024 * 1024)
    return fixed, height * width * 12


def gfg_resources(height, width, parameters, frames):
    """GFG/FGF: a full-resolution working frame plus a capped band-resident window.

    The AFM accumulators stay spill-backed; the fixed window reserves one
    full-resolution frame working set (12 bytes/pixel) plus the band buffer so
    large stacks such as 8K GFG do not under-reserve.
    """
    fixed = height * width * 12 + min(height * width * 8, 64 * 1024 * 1024)
    return fixed, height * width * 12


def dct_resources(height, width, parameters, frames):
    """DCT: only the tiny block maps stay resident; the fused image spills to scratch.

    The variance and best-index maps hold ``(h/block) * (w/block) * 8`` bytes --
    a few megabytes even at 8K -- so the fixed window is those maps plus a short
    row band, and each worker keeps one frame's decode-plus-variance workspace.
    """
    block = parameters.get('block_size', 8)
    map_h, map_w = (height + block - 1) // block, (width + block - 1) // block
    fixed = map_h * map_w * 8 + min(height, 128) * width * 12
    return fixed, height * width * 12


def dtcwt_resources(height, width, parameters, frames):
    from fusion_methods.dtcwt import estimate_working_set
    return estimate_working_set(height, width, parameters['N'], frames)


def _openfocus_needs_tiles(frames, threshold, *, height=None, width=None, **_kwargs):
    from core.multi_focus_fusion import _DEFAULT_TILE_THRESHOLD
    if not frames:
        return False
    h, w = _frame_hw(frames, height, width)
    return threshold != _DEFAULT_TILE_THRESHOLD and max(h, w) > threshold


def openfocus_a_needs_tiles(frames, threshold, **kwargs):
    return _openfocus_needs_tiles(frames, threshold, **kwargs)


def openfocus_b_needs_tiles(frames, threshold, **kwargs):
    return _openfocus_needs_tiles(frames, threshold, **kwargs)


def _spatial_needs_tiles(algorithm, frames, threshold, *, height=None, width=None,
                         parameters=None, memory_overhead=0, size_trigger=True, **_kwargs):
    from core.algorithms import get_fusion, resolve_fusion_parameters, resolve_runner
    from core.multi_focus_fusion import _DEFAULT_TILE_THRESHOLD, memory_budget_bytes
    if not frames:
        return False
    h, w = _frame_hw(frames, height, width)
    if size_trigger and threshold != _DEFAULT_TILE_THRESHOLD and max(h, w) > threshold:
        return True
    values = resolve_fusion_parameters(algorithm) if parameters is None else parameters
    estimate = resolve_runner(get_fusion(algorithm).resource_estimator)
    return sum(estimate(h, w, values, len(frames))) + memory_overhead > memory_budget_bytes()


def fit_spatial_tile(estimator, values, count, block, budget):
    """Largest square tile that fits one worker, down to the minimum planned edge."""
    lower = min(block, 64)
    while lower < block:
        edge = (lower + block + 1) // 2
        if sum(estimator(edge, edge, values, count)) <= budget:
            lower = edge
        else:
            block = edge - 1
    return lower


def guided_needs_tiles(frames, threshold, **kwargs):
    return _spatial_needs_tiles('guided_filter', frames, threshold, **kwargs)


def gfg_needs_tiles(frames, threshold, **kwargs):
    return _spatial_needs_tiles('gfgfgf', frames, threshold, **kwargs)


def dct_needs_tiles(frames, threshold, **kwargs):
    return _spatial_needs_tiles('dct', frames, threshold, **kwargs)


def dtcwt_needs_tiles(frames, threshold, **kwargs):
    return _spatial_needs_tiles('dtcwt', frames, threshold, size_trigger=False, **kwargs)


def _stack_footprint_exceeds(frames, tile_threshold: int, height=None, width=None) -> bool:
    if not frames:
        return False
    first, itemsize = frames[0], np.dtype(frames[0].dtype).itemsize
    if first.ndim >= 2:
        h = int(height) if height is not None else first.shape[0]
        w = int(width) if width is not None else first.shape[1]
        bytes_per_frame = itemsize * h * w * int(np.prod(first.shape[2:]))
    else:
        bytes_per_frame = itemsize * int(np.prod(first.shape)) if first.ndim else itemsize
    return len(frames) * bytes_per_frame > (tile_threshold ** 2) * 3


def neural_needs_tiles(frames, threshold, *, height=None, width=None, **_kwargs):
    h, w = _frame_hw(frames, height, width)
    return max(h, w) > threshold or _stack_footprint_exceeds(frames, threshold, height=h, width=w)


def attention_needs_tiles(frames, threshold, *, height=None, width=None, device='CPU',
                          linear_layers=False):
    """Keep whole-frame inference only when its host and device budgets fit."""
    from constants import TILE_THRESHOLD
    h, w = _frame_hw(frames, height, width)
    if max(h, w) > threshold and not (linear_layers and str(device).upper() == 'TORCH_CUDA'
                                       and threshold >= TILE_THRESHOLD
                                       and max(h, w) <= _V4_WHOLEFRAME_MAX_EDGE):
        return True
    if not (linear_layers and str(device).upper() == 'TORCH_CUDA'):
        if _stack_footprint_exceeds(frames, threshold, height=h, width=w):
            return True
    from core.resource_policy import probe_resources, ram_ceiling, vram_budget
    from core.source_frames import frame_resolution_bytes, source_cache_growth_bytes
    from fusion_methods.neural_common import attention_inference_bytes
    first = frames[0]
    channels = first.shape[2] if first.ndim == 3 else 1
    host, vram = attention_inference_bytes(len(frames), h, w, channels, device, linear_layers=linear_layers)
    host += max(map(frame_resolution_bytes, frames)) + source_cache_growth_bytes(frames)
    snapshot = probe_resources(device)
    return host > ram_ceiling(snapshot) or (vram > 0 and vram > vram_budget(snapshot))


def stackmffv4_needs_tiles(frames, threshold, **kwargs):
    return attention_needs_tiles(frames, threshold, linear_layers=True, **kwargs)


def stackmffv2_needs_tiles(frames, threshold, *, height=None, width=None, device=None, **_kwargs):
    """Tile when geometry or the attention working set exceeds its budget."""
    from core.resource_policy import ResourceLimitError
    from fusion_methods.stackmff_v2 import _prepare_inference
    h, w = _frame_hw(frames, height, width)
    if max(h, w) > threshold or _stack_footprint_exceeds(frames, threshold, height=h, width=w):
        return True
    try:
        _prepare_inference(frames, None, False, height=h, width=w, device=device or 'CPU')
    except ResourceLimitError:
        return True
    return False


def _perspective_kwargs(parameters):
    kw = {k: parameters.get(k) for k in (
        'max_shift_x_ratio', 'max_shift_y_ratio', 'max_rotation_deg', 'max_scale_change')}
    kw['failure_policy'] = parameters['failure_policy']
    kw['auto_crop'] = parameters.get('auto_crop', True)
    kw['interpolation'] = parameters.get('interpolation', 'lanczos')
    return kw


def registration_homography(registration, images, thread_count=4, should_cancel=None, **parameters):
    return registration._process_homography(
        images, thread_count=thread_count, should_cancel=should_cancel, **_perspective_kwargs(parameters))


def registration_ecc(registration, images, thread_count=4, should_cancel=None, **parameters):
    return registration._process_ecc(
        images, thread_count=thread_count, should_cancel=should_cancel,
        stage_budget=parameters.get('stage_budget'),
        progress_callback=parameters.get('progress_callback'),
        iterations=parameters['iterations'], epsilon=parameters['epsilon'],
        **_perspective_kwargs(parameters))


def registration_openfocus(registration, images, thread_count=4, should_cancel=None, **parameters):
    from core.registration import _align_openfocus_impl, deferred_warp_threads
    rx = float(getattr(registration, 'max_shift_x_ratio', None) or parameters['max_shift_x_ratio'])
    ry = float(getattr(registration, 'max_shift_y_ratio', None) or parameters['max_shift_y_ratio'])
    if getattr(registration, 'max_shift_x_ratio', None) == 0:
        rx = 0.0
    if getattr(registration, 'max_shift_y_ratio', None) == 0:
        ry = 0.0
    explicit_crop = getattr(registration, '_explicit_auto_crop', None)
    auto_crop = bool(parameters['auto_crop'] if explicit_crop is None else explicit_crop)
    explicit_interp = getattr(registration, 'openfocus_interpolation', None)
    interp = parameters['interpolation'] if explicit_interp is None else explicit_interp
    with deferred_warp_threads(thread_count if thread_count and thread_count > 0 else None):
        return _align_openfocus_impl(
            images, should_cancel=should_cancel, max_shift_ratio=max(rx, ry),
            max_shift_x_ratio=rx, max_shift_y_ratio=ry,
            failure_policy=parameters['failure_policy'],
            reference_frame=parameters['reference_frame'],
            rotation=parameters['rotation'], magnification=parameters['magnification'],
            alignment_roi=getattr(registration, 'alignment_roi', None),
            auto_crop=auto_crop, interpolation=interp, defer_warps=registration.defer_warps,
            output_path=parameters.get('output_path'),
            plan_callback=lambda plan: setattr(registration, 'alignment_plan', plan),
            dispatch_callback=registration._record_dispatch,
            progress_callback=parameters.get('progress_callback'))


def depth_dct(images, progress_callback=None, should_cancel=None, **parameters):
    from core.depth_map import _measure_dct
    return _measure_dct(images, progress_callback, should_cancel,
                        kernel_size=parameters['kernel_size'],
                        block_size=parameters.get('block_size', 8),
                        thread_count=parameters.get('thread_count'))


def depth_gfg(images, progress_callback=None, should_cancel=None, **parameters):
    from core.depth_map import _measure_gfgfgf
    return _measure_gfgfgf(images, progress_callback, should_cancel,
                           kernel_size=parameters['kernel_size'], thread_count=parameters.get('thread_count'))


def depth_dtcwt(images, progress_callback=None, should_cancel=None, **parameters):
    from core.depth_map import _measure_dtcwt
    return _measure_dtcwt(images, progress_callback, should_cancel,
                          nlevels=parameters['N'], thread_count=parameters.get('thread_count'))


def depth_stackmffv4(images, progress_callback=None, should_cancel=None, **parameters):
    from core.depth_map import _measure_stackmffv4
    return _measure_stackmffv4(
        images, progress_callback, should_cancel,
        model_path=parameters.get('model_path'), use_gpu=parameters.get('use_gpu', True),
        execution_plan=parameters.get('execution_plan'), mode=parameters.get('mode', 'soft'),
        smoothing=parameters.get('smoothing', 0.0))


def depth_neural(images, progress_callback=None, should_cancel=None, **parameters):
    from core.depth_map import _measure_stackmffv3
    return _measure_stackmffv3(
        images, progress_callback, should_cancel,
        model_path=parameters.get('model_path'), use_gpu=parameters.get('use_gpu', True),
        execution_plan=parameters.get('execution_plan'), mode=parameters['mode'],
        inference_scale=parameters['inference_scale'],
        smoothing=parameters.get('smoothing', 0.0))


def depth_stackmffv2(images, progress_callback=None, should_cancel=None, **parameters):
    from core.depth_map import _measure_stackmffv2
    return _measure_stackmffv2(
        images, progress_callback, should_cancel,
        model_path=parameters.get('model_path'), use_gpu=parameters.get('use_gpu', True),
        execution_plan=parameters.get('execution_plan'), thread_count=parameters.get('thread_count'),
        resource_preference=parameters.get('resource_preference', RESOURCE_PREFERENCE_DEFAULT),
        smoothing=parameters.get('smoothing', 0.0))


def depth_openfocus_b(images, progress_callback=None, should_cancel=None, **parameters):
    from fusion_methods.openfocus_depth import depth_map, openfocus_b_use_half_depth
    h, w = images[0].shape[:2]
    use_half = openfocus_b_use_half_depth(h, w)
    return depth_map(images, None, 2 * parameters['radius'] + 1, parameters['smoothing'],
                     should_cancel, progress_callback, thread_count=parameters.get('thread_count'),
                     half_resolution=use_half, preserve_detail=use_half, feather=parameters['feather'],
                     use_gpu=parameters.get('use_gpu', True), _background=True)


def depth_openfocus_c(images, progress_callback=None, should_cancel=None, **parameters):
    from fusion_methods.openfocus_depth import depth_map
    return depth_map(images, None, 17, parameters['smoothing'], should_cancel, progress_callback,
                     thread_count=parameters.get('thread_count'), half_resolution=True,
                     use_gpu=parameters.get('use_gpu', True))
