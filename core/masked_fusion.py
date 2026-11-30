"""Re-fuse painted regions using only the sources eligible at those pixels."""
from collections import defaultdict

import numpy as np

from core.algorithms import resolve_runner
from core.frame_storage import create_frame, frame_region
from core.registration import _check_cancel
from core.source_frames import crop_frame, exposure_frames, resolve_frame


def _context_rect(rect, width, height, halo, grid):
    x, y, w, h = rect
    left = max(0, (x - halo) // grid * grid)
    top = max(0, (y - halo) // grid * grid)
    right = min(width, (x + w + halo + grid - 1) // grid * grid)
    bottom = min(height, (y + h + halo + grid - 1) // grid * grid)
    return left, top, right - left, bottom - top


def _join_contexts(entries):
    """Share overlapping fusion context without extending work to empty gaps."""
    batches = []
    for rect, regions in entries:
        ax, ay, aw, ah = rect
        for i, (other, patches) in enumerate(batches):
            bx, by, bw, bh = other
            intersection = (min(ax + aw, bx + bw) - max(ax, bx),
                            min(ay + ah, by + bh) - max(ay, by))
            if min(intersection) <= 0:
                continue
            x, y = min(ax, bx), min(ay, by)
            width, height = max(ax + aw, bx + bw) - x, max(ay + ah, by + bh) - y
            if width * height > min(1024 * 1024, aw * ah + bw * bh):
                continue
            patches.extend(regions)
            batches[i] = (x, y, width, height), patches
            break
        else:
            batches.append((rect, regions))
    return batches


def _single_source(frame, result, should_cancel):
    pixels = resolve_frame(frame, should_cancel=should_cancel)
    if pixels.ndim == 2 and result.ndim == 3:
        pixels = pixels[..., None]
    elif pixels.ndim == 3 and result.ndim == 2:
        pixels = pixels[..., 0]
    if pixels.dtype == np.uint16:
        with frame_region(pixels) as view:
            pixels = view.astype(np.float32)
            pixels *= 255.0 / 65535.0
    return pixels


def compose_masked_fusion(fusion, result, sources, regions, parameters, *,
                          reverse, gains, focus, focus_callback, progress_callback,
                          should_cancel, ecc_warp, thread_count, model_path, algorithm_block_size=None):
    """Reuse prepared sources and the method's own ROI context for every subset."""
    from core.multi_focus_fusion import MultiFocusFusion
    from core.render_context import store_rendered_focus

    height, width = result.shape[:2]
    count = len(sources)
    spec = fusion.descriptor
    roi_parameters = (parameters if algorithm_block_size is None else
                      {**parameters, 'block_size': algorithm_block_size})
    halo, grid = ((max(width, height), 1) if spec.roi is None
                  else resolve_runner(spec.roi)(roi_parameters, width, height))
    if fusion.base_frame != 'none':
        halo += 4 * fusion.BASE_CORRECTION_SIGMA
    halo = int(halo)
    grouped = defaultdict(list)
    for region in regions:
        x, y, w, h = region.rect
        w, h = min(w, width - x), min(h, height - y)
        if w <= 0 or h <= 0:
            continue
        pixels = region.pixels[:h, :w]
        if not np.any(pixels):
            continue
        if len(region.excluded) == count:
            from locales import trans
            raise ValueError(trans.t('fusion_mask_all_excluded'))
        rect = ((x, y, w, h) if len(region.excluded) == count - 1
                else _context_rect((x, y, w, h), width, height, halo, grid))
        grouped[region.excluded, rect].append((x, y, w, h, pixels))
    by_sources = defaultdict(list)
    for (excluded, rect), patches in grouped.items():
        by_sources[excluded].append((rect, patches))
    jobs = [(excluded, rect, patches) for excluded, entries in by_sources.items()
            for rect, patches in (_join_contexts(entries) if len(excluded) < count - 1 else entries)]
    if not grouped:
        if focus:
            focus_callback(*focus)
        return result
    if not result.flags.writeable:
        writable = create_frame(result.shape, result.dtype)
        np.copyto(writable, result)
        result = writable

    depth = None
    if focus and focus_callback is not None:
        positions, scale = focus
        depth, _ = store_rendered_focus(positions, scale, positions.shape, should_cancel=should_cancel)
    patch_fusion = None
    report = getattr(progress_callback, 'mask', None)
    if report is not None:
        report(0, len(jobs))
    for done, (excluded, rect, patches) in enumerate(jobs, 1):
        _check_cancel(should_cancel)
        excluded = set(excluded)
        if reverse:
            excluded = {count - 1 - index for index in excluded}
        selected = tuple(index for index in range(count) if index not in excluded)
        left, top, _, _ = rect
        frames = [crop_frame(sources[index], *rect, should_cancel=should_cancel,
                             store_source=False) for index in selected]
        if gains is not None:
            frames = exposure_frames(frames, (gains[i] for i in selected), should_cancel,
                                     normalize=any(frame.dtype == np.uint16 for frame in sources))
        patch_focus = []
        if len(frames) == 1:
            patch = _single_source(frames[0], result, should_cancel)
        else:
            if patch_fusion is None:
                patch_fusion = MultiFocusFusion(
                    algorithm=fusion.algorithm, use_gpu=fusion.use_gpu,
                    tile_enabled=fusion.tile_enabled, tile_block_size=fusion.tile_block_size,
                    tile_overlap=fusion.tile_overlap, tile_threshold=fusion.tile_threshold,
                    ai_batch_size=fusion.ai_batch_size, base_frame=fusion.base_frame,
                    sort_mode='off', exposure_match=False,
                    resource_preference=fusion.resource_preference, fusion_parameters=parameters,
                )

            def capture_patch(positions, scale):
                patch_focus[:] = [positions, scale]

            options = {'thread_count': thread_count}
            if algorithm_block_size is not None:
                options['block_size'] = algorithm_block_size
            if model_path is not None:
                options['model_path'] = model_path
            if depth is not None:
                options['focus_callback'] = capture_patch
            patch = patch_fusion._fuse_under_lease(
                frames, None, should_cancel, None, ecc_warp=ecc_warp, **options)
            if patch_fusion._actual_device is not None and not spec.neural:
                fusion._record_openfocus_device(patch_fusion._actual_device)
        if patch is None:
            raise RuntimeError('The fusion method returned no image for a masked region')
        for x, y, w, h, pixels in patches:
            _check_cancel(should_cancel)
            window = np.s_[y:y + h, x:x + w]
            patch_window = np.s_[y - top:y - top + h, x - left:x - left + w]
            with frame_region(result, window, write=True, writeback=True) as dest, \
                    frame_region(patch, patch_window) as values:
                np.copyto(dest, values, where=pixels[..., None] if dest.ndim == 3 else pixels,
                          casting='unsafe')
            if depth is not None:
                with frame_region(depth, window, write=True, writeback=True) as dest:
                    if len(selected) == 1:
                        dest[pixels] = selected[0] / (count - 1)
                    elif patch_focus:
                        positions, scale = patch_focus
                        with frame_region(positions, patch_window) as values:
                            local = values[pixels].astype(np.float32)
                        local *= (len(selected) - 1) / scale
                        dest[pixels] = np.interp(local, np.arange(len(selected)), selected) / (count - 1)
                    else:
                        dest[pixels] = np.nan
        del patch
        if report is not None:
            report(done, len(jobs))
    if depth is not None:
        focus_callback(depth, 1.0)
    return result
