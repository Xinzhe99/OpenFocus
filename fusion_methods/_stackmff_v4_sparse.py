"""Sparse Top-K tiled StackMFF V4 inference for ONNX / DirectML / CPU desktop runs.

The dense tiled path feeds every tile's full ``N``-frame stack through the
single-pass ``stackmff_v4_flash.onnx`` graph, so compute scales as
``tiles x N`` and the VRAM/RAM plan shrinks tiles toward 448-512 px on large
stacks.  This module keeps the same tiling and feathering but, per tile, runs
only the few source frames that are actually in focus there:

1. one global low-resolution preview forward (long edge capped at 768 px)
   yields whole-stack focus probabilities with full global context;
2. each native tile maps into the preview grid and keeps the frames that
   carry its top probability mass (with +/-1 focus neighbours), capped so a
   tile never approaches the whole stack.

Each tile is then fused from ``K << N`` frames, cutting ONNX work by ``N/K``
and letting ``plan_neural_tiles`` keep a large block instead of fragmenting.
The focus map is remapped from tile-local ``0..K-1`` back to original frame
indices before it is blended into the global accumulator.
"""
from __future__ import annotations

from constants import RESOURCE_PREFERENCE_DEFAULT
import os

import numpy as np

_PREVIEW_LONG_EDGE = 768
_MIN_FRAMES = 16
_MASS_THRESHOLD = 0.05
_MIN_K, _MAX_K = 8, 12
_FULL_STACK_RATIO = 0.75


def _preview_dims(height: int, width: int) -> tuple[int, int]:
    scale = min(1.0, _PREVIEW_LONG_EDGE / float(max(height, width)))
    return max(1, int(round(height * scale))), max(1, int(round(width * scale)))


def _preview_luma(frames, height: int, width: int, should_cancel):
    """Per-frame INTER_AREA luma at preview size, resolved and released one at a time."""
    import cv2
    from core import source_frames
    from core.frame_storage import frame_region
    from core.registration import _check_cancel
    preview = []
    with source_frames.without_source_cache_growth():
        for frame in frames:
            _check_cancel(should_cancel)
            raw = frame if isinstance(frame, np.ndarray) else source_frames.resolve_frame(frame, should_cancel=should_cancel)
            with frame_region(raw) as pixels:
                if pixels.ndim == 3:
                    gray = cv2.cvtColor(pixels, cv2.COLOR_BGR2GRAY) if pixels.shape[2] == 3 else pixels[:, :, 0]
                else:
                    gray = pixels
                preview.append(cv2.resize(gray, (width, height), interpolation=cv2.INTER_AREA))
            del raw
    return preview


def _select_active(tile_probs: np.ndarray, count: int) -> tuple[int, ...]:
    """Top-area-mass frames (with +/-1 neighbours) that carry one tile's focus.

    Selection is driven by each frame's area-weighted probability mass over the tile,
    not its peak or raw argmax: a per-pixel argmax is hijacked at flat/zero-crossing
    pixels where every defocused frame ties and the lowest index wins, and a peak is
    hijacked by a single such pixel.  Mass dilutes both, so only the frames that truly
    carry the tile's focus survive -- plus their +/-1 focus-transition neighbours.
    """
    mass = tile_probs.sum(axis=(1, 2))
    mmax = float(mass.max()) if mass.size else 0.0
    if mmax <= 0.0:
        return tuple(range(count))
    significant = np.flatnonzero(mass >= mmax * _MASS_THRESHOLD)
    top_k = int(min(_MAX_K, max(_MIN_K, round(count * 0.25))))
    order = significant[np.argsort(mass[significant])[::-1][:top_k]]
    active = set(order.tolist()) | set(significant.tolist())
    expanded = {j for i in active for j in (i - 1, i, i + 1) if 0 <= j < count}
    active = sorted(expanded)
    cap_k = min(count, max(12, count // 3))
    if len(active) >= int(count * _FULL_STACK_RATIO):
        return tuple(range(count))
    if len(active) > cap_k:
        keep = sorted(active, key=lambda i: -float(mass[i]))[:cap_k]
        expanded = {j for i in keep for j in (i - 1, i, i + 1) if 0 <= j < count}
        active = sorted(sorted(expanded, key=lambda i: -float(mass[i]))[:cap_k])
    return tuple(active)


def select_tile_active_frames(frames, tiles, model_path, use_gpu, mode='soft', should_cancel=None,
                              thread_count=None, resource_preference=RESOURCE_PREFERENCE_DEFAULT, *,
                              preview_probs=None, smoothing=0.0):
    """Return one ordered original-frame-index tuple per tile, or ``None`` when the gate fails."""
    from core.registration import _check_cancel
    count = len(frames)
    if count < _MIN_FRAMES or len(tiles) <= 1:
        return None
    height, width = frames[0].shape[:2]
    if preview_probs is None:
        from fusion_methods import stackmffv4
        preview_h, preview_w = _preview_dims(height, width)
        preview = _preview_luma(frames, preview_h, preview_w, should_cancel)
        sigma = 0.0 if str(mode).lower() == 'hard' else stackmffv4.SOFT_SIGMA
        preview_probs = stackmffv4.model_probabilities(preview, model_path, use_gpu, sigma,
                                                       should_cancel, thread_count, resource_preference)
    probs = np.asarray(preview_probs)
    preview_h, preview_w = probs.shape[-2:]
    selected = []
    for x0, y0, x1, y1 in tiles:
        _check_cancel(should_cancel)
        px0 = min(int(x0 * preview_w / width), preview_w - 1)
        px1 = min(max(px0 + 1, int(x1 * preview_w / width)), preview_w)
        py0 = min(int(y0 * preview_h / height), preview_h - 1)
        py1 = min(max(py0 + 1, int(y1 * preview_h / height)), preview_h)
        selected.append(_select_active(probs[:, py0:py1, px0:px1], count))
    return selected


def fuse_tiled_stackmffv4_sparse(self, imgs, img_dir, height, width, channels, block_size, overlap, **kwargs):
    """Sparse-Top-K tiled V4 fusion; falls back to the dense grid when the gate fails."""
    from core import resource_policy as policy, source_frames
    from core.algorithms import resolve_runner
    from core.models.attention_workspace import v4_cuda_target_block
    from core.multi_focus_fusion import _ai_effective_tiling, _effective_tile_overlap, _planned_tile_overlap
    from core.registration import _check_cancel
    from fusion_methods import stackmffv4
    from fusion_methods.neural_common import ATTENTION_PAD_ALIGN, copy_tile_colors
    from fusion_methods.neural_runtime import (NeuralTileMemoryError, apply_inference_budget,
                                               estimate_linear_device_bytes, estimate_linear_inference_bytes,
                                               resolve_job_device, start_inference_job)
    from utils.performance_profile import current as _profile
    from utils.weights import weights_path

    label = kwargs.pop('label', 'StackMFF V4')
    requested_block = kwargs.pop('requested_block', block_size)
    default_weights = kwargs.pop('default_weights', None) or self.descriptor.weights or stackmffv4.DEFAULT_WEIGHTS
    mode_normalizer = kwargs.pop('mode_normalizer', stackmffv4.normalize_mode)
    should_cancel = kwargs.pop('should_cancel', None)
    progress_callback = kwargs.pop('progress_callback', None)
    out_dtype = kwargs.pop('out_dtype', np.uint8)
    exposure_gains = kwargs.pop('exposure_gains', None)
    thread_count = kwargs.pop('thread_count', None)
    focus_callback = kwargs.pop('focus_callback', None)
    resource_preference = kwargs.get('resource_preference', RESOURCE_PREFERENCE_DEFAULT)

    def _fallback():
        return self._fuse_tiled_neural(imgs, img_dir, height, width, channels, requested_block, overlap,
                                       label=label, default_weights=default_weights,
                                       mode_normalizer=mode_normalizer, should_cancel=should_cancel,
                                       progress_callback=progress_callback, out_dtype=out_dtype,
                                       exposure_gains=exposure_gains, thread_count=thread_count,
                                       focus_callback=focus_callback, **kwargs)

    if imgs is None or len(imgs) < _MIN_FRAMES:
        return _fallback()
    count = len(imgs)
    model_path = kwargs.get('model_path') or weights_path(os.path.basename(default_weights))
    requested_device = resolve_job_device(self.use_gpu, linear_layers=True, model_path=model_path)
    mode = mode_normalizer(kwargs.get('mode', self.fusion_parameters.get('mode', 'soft')))
    kwargs['mode'] = mode
    smoothing = float(kwargs.get('smoothing', self.fusion_parameters.get('smoothing', 0.0)) or 0.0)
    kwargs['smoothing'] = smoothing
    hard_pick = mode == 'hard'
    profile = _profile()
    target_block = v4_cuda_target_block(requested_block, height, width, requested_device)
    minimum = min(requested_block, max(ATTENTION_PAD_ALIGN, 1))
    resident_output = height * width * (channels + 1 + (focus_callback is not None)) * 4
    remaining_output = height * width * channels * np.dtype(out_dtype).itemsize + min(height, 128) * width
    source_resolution = max(map(source_frames.frame_resolution_bytes, imgs), default=0)
    source_cache = source_frames.source_cache_growth_bytes(imgs)
    policy.require_memory(resident_output + remaining_output)
    acc, weight, focus = self._alloc_tile_accumulators(height, width, channels, focus_callback is not None,
                                                       hard_pick, should_cancel)
    try:
        sparse_count = min(count, max(_MAX_K, count // 3))
        with profile.stage('plan_neural_tiles'):
            planned_block, tile_plan = policy.plan_neural_tiles(
                sparse_count, height, width, channels, target_block, requested_device, estimate_linear_inference_bytes,
                directory=False, itemsize=max(f.dtype.itemsize for f in imgs),
                source_resolution_bytes=source_resolution, source_cache_bytes=source_cache,
                output_bytes=remaining_output, resident_output_bytes=resident_output, streamed_crops=False,
                estimate_device=estimate_linear_device_bytes, preference=self.resource_preference,
                user_threads=thread_count)
        overlap = _planned_tile_overlap(overlap, requested_block, planned_block)
        block_size, _, tile_coords = _ai_effective_tiling(sparse_count, planned_block, height, width, overlap,
                                                         self.ai_batch_size, 1)
        overlap = _effective_tile_overlap(overlap, block_size)
        try:
            active_list = select_tile_active_frames(imgs, tile_coords, model_path, self.use_gpu, mode, should_cancel,
                                                    thread_count, resource_preference, smoothing=smoothing)
        except (NeuralTileMemoryError, policy.ResourceLimitError):
            # The preview gate plans and admits its own full-stack budget at preview
            # resolution; on a tight machine that admission can refuse the whole preview
            # (issue 809), which is the sparse path being unviable, not a failed tile.
            start_inference_job()
            return _fallback()
        if active_list is None:
            return _fallback()
        # Apply the tile budget only after the gate: select_tile_active_frames re-plans and
        # re-applies its own budget for the preview forward inside the gate.
        apply_inference_budget(tile_plan, retry_block=(
            max(minimum, (planned_block * 3 // 4 // ATTENTION_PAD_ALIGN) * ATTENTION_PAD_ALIGN)
            if planned_block > minimum else None))

        normalize_stack = any(f.dtype == np.uint16 for f in imgs)
        runner = resolve_runner(self.descriptor.runner)
        total = len(tile_coords)
        if progress_callback is not None:
            progress_callback(0, total)

        def _capture(positions, _scale):
            nonlocal tile_focus
            tile_focus = positions

        for tile_index, (x0, y0, x1, y1) in enumerate(tile_coords):
            _check_cancel(should_cancel)
            active = active_list[tile_index]
            region = np.s_[y0:y1, x0:x1]
            crops = []
            for index in active:
                _check_cancel(should_cancel)
                gain = exposure_gains[index] if exposure_gains is not None else 1.0
                with source_frames.borrow_frame_region(imgs[index], region, should_cancel=should_cancel) as pixels:
                    crops.append(copy_tile_colors(pixels, normalize_stack, gain))
            tile_focus = None
            runner_params = dict(kwargs, model_path=model_path, should_cancel=should_cancel, tile_plan=tile_plan)
            if focus_callback is not None:
                runner_params['focus_callback'] = _capture
            with profile.stage('runner'):
                fused_tile = self._normalize_tile_output(runner(self, crops, None, **runner_params))
            _check_cancel(should_cancel)
            tile_h, tile_w = fused_tile.shape[:2]
            if focus is not None:
                if tile_focus is None or np.asarray(tile_focus).shape != (tile_h, tile_w):
                    raise RuntimeError('Sparse V4 fusion returned no matching focus positions for a tile')
                local = np.asarray(tile_focus)
                active_arr = np.asarray(active, dtype=np.float32)
                if local.dtype.kind == 'f' and not hard_pick:
                    clamped = np.clip(local, 0.0, float(len(active) - 1))
                    lo = np.floor(clamped).astype(np.intp)
                    hi = np.minimum(lo + 1, len(active) - 1)
                    frac = (clamped - lo).astype(np.float32)
                    contiguous = (active_arr[hi] - active_arr[lo]) == 1.0
                    nearest = active_arr[np.clip(np.rint(clamped).astype(np.intp), 0, len(active) - 1)]
                    tile_focus = np.where(contiguous, active_arr[lo] + frac, nearest)
                else:
                    idx = np.rint(local).astype(np.intp) if local.dtype.kind == 'f' else local.astype(np.intp)
                    tile_focus = active_arr[np.clip(idx, 0, len(active) - 1)]
            with profile.stage('accumulate'):
                weight2d = self._compute_tile_weights(x0, y0, x1, y1, tile_w, tile_h, width, height, overlap)
                self._accumulate_tile_blend(acc, weight, x0, y0, tile_h, tile_w, fused_tile, weight2d, channels,
                                            hard_pick=hard_pick, focus=focus, tile_focus=tile_focus)
            if progress_callback is not None:
                progress_callback(tile_index + 1, total)
    except NeuralTileMemoryError:
        start_inference_job()
        return _fallback()

    with profile.stage('normalize'):
        fused = self._finalize_tile_accumulator(acc, weight, out_dtype, should_cancel,
                                                hard_pick=hard_pick, focus=focus, channels=channels)
    if focus is not None:
        focus_callback(focus, count - 1)
    return fused
