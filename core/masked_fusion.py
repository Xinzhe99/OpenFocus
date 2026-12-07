"""Re-fuse painted regions using only the sources eligible at those pixels."""
from collections import defaultdict
import numpy as np

from core.algorithms import resolve_runner
from core.frame_storage import create_frame, frame_region
from core.registration import _check_cancel
from core.source_frames import crop_frame, exposure_frames, resolve_frame


def _context_rect(rect, width, height, halo, grid):
    x, y, w, h = rect
    left, top = max(0, (x - halo) // grid * grid), max(0, (y - halo) // grid * grid)
    right, bottom = min(width, (x + w + halo + grid - 1) // grid * grid), min(height, (y + h + halo + grid - 1) // grid * grid)
    return left, top, right - left, bottom - top


def _join_contexts(entries):
    batches = []
    for rect, regions in entries:
        ax, ay, aw, ah = rect
        for i, ((bx, by, bw, bh), patches) in enumerate(batches):
            if min(min(ax + aw, bx + bw) - max(ax, bx), min(ay + ah, by + bh) - max(ay, by)) <= 0:
                continue
            x, y = min(ax, bx), min(ay, by)
            w, h = max(ax + aw, bx + bw) - x, max(ay + ah, by + bh) - y
            if w * h > min(1024 * 1024, aw * ah + bw * bh):
                continue
            patches.extend(regions)
            batches[i] = (x, y, w, h), patches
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
            pixels = view.astype(np.float32) * (255.0 / 65535.0)
    return pixels


def compose_masked_fusion(fusion, result, sources, regions, parameters, *,
                          reverse, gains, focus, focus_callback, progress_callback,
                          should_cancel, ecc_warp, thread_count, model_path, algorithm_block_size=None):
    """Reuse prepared sources and the method's own ROI context for every subset."""
    from core.multi_focus_fusion import MultiFocusFusion
    from core.render_context import store_rendered_focus

    height, width = result.shape[:2]
    count, spec = len(sources), fusion.descriptor
    roi_params = parameters if algorithm_block_size is None else {**parameters, 'block_size': algorithm_block_size}
    halo, grid = ((max(width, height), 1) if spec.roi is None else resolve_runner(spec.roi)(roi_params, width, height))
    halo = int(halo + (4 * fusion.BASE_CORRECTION_SIGMA if fusion.base_frame != 'none' else 0))
    grouped = defaultdict(list)
    for region in regions:
        x, y, w, h = region.rect
        w, h = min(w, width - x), min(h, height - y)
        if w <= 0 or h <= 0 or not np.any(pixels := region.pixels[:h, :w]):
            continue
        if len(region.excluded) == count:
            from locales import trans
            raise ValueError(trans.t('fusion_mask_all_excluded'))
        rect = (x, y, w, h) if len(region.excluded) == count - 1 else _context_rect((x, y, w, h), width, height, halo, grid)
        grouped[region.excluded, rect].append((x, y, w, h, pixels))
    if not grouped:
        if focus:
            focus_callback(*focus)
        return result
    by_sources = defaultdict(list)
    for (excluded, rect), patches in grouped.items():
        by_sources[excluded].append((rect, patches))
    jobs = [(excluded, rect, patches) for excluded, entries in by_sources.items()
            for rect, patches in (_join_contexts(entries) if len(excluded) < count - 1 else entries)]
    if not result.flags.writeable:
        writable = create_frame(result.shape, result.dtype)
        np.copyto(writable, result)
        result = writable
    depth = None
    if focus and focus_callback is not None:
        depth, _ = store_rendered_focus(*focus, focus[0].shape, should_cancel=should_cancel)
    patch_fusion = None
    report = getattr(progress_callback, 'mask', None)
    if report is not None:
        report(0, len(jobs))
    for done, (excluded, rect, patches) in enumerate(jobs, 1):
        _check_cancel(should_cancel)
        excl = {count - 1 - i for i in excluded} if reverse else set(excluded)
        selected = tuple(i for i in range(count) if i not in excl)
        left, top, _, _ = rect
        frames = [crop_frame(sources[i], *rect, should_cancel=should_cancel, store_source=False) for i in selected]
        if gains is not None:
            frames = exposure_frames(frames, (gains[i] for i in selected), should_cancel,
                                     normalize=any(f.dtype == np.uint16 for f in sources))
        patch_focus = []
        if len(frames) == 1:
            patch = _single_source(frames[0], result, should_cancel)
        else:
            if patch_fusion is None:
                patch_fusion = MultiFocusFusion(
                    algorithm=fusion.algorithm, use_gpu=fusion.use_gpu, tile_enabled=fusion.tile_enabled,
                    tile_block_size=fusion.tile_block_size, tile_overlap=fusion.tile_overlap,
                    tile_threshold=fusion.tile_threshold, ai_batch_size=fusion.ai_batch_size,
                    base_frame=fusion.base_frame, sort_mode='off', exposure_match=False,
                    resource_preference=fusion.resource_preference, fusion_parameters=parameters,
                )
            options = {'thread_count': thread_count}
            if algorithm_block_size is not None:
                options['block_size'] = algorithm_block_size
            if model_path is not None:
                options['model_path'] = model_path
            if depth is not None:
                options['focus_callback'] = lambda positions, scale: patch_focus.__setitem__(slice(None), [positions, scale])
            patch = patch_fusion._fuse_under_lease(frames, None, should_cancel, None, ecc_warp=ecc_warp, **options)
            if patch_fusion._actual_device is not None and not spec.neural:
                fusion._record_openfocus_device(patch_fusion._actual_device)
        if patch is None:
            raise RuntimeError('The fusion method returned no image for a masked region')
        for x, y, w, h, pixels in patches:
            _check_cancel(should_cancel)
            window = np.s_[y:y + h, x:x + w]
            patch_window = np.s_[y - top:y - top + h, x - left:x - left + w]
            with frame_region(result, window, write=True, writeback=True) as dest, frame_region(patch, patch_window) as values:
                np.copyto(dest, values, where=pixels[..., None] if dest.ndim == 3 else pixels, casting='unsafe')
            if depth is not None:
                with frame_region(depth, window, write=True, writeback=True) as dest:
                    if len(selected) == 1:
                        dest[pixels] = selected[0] / (count - 1)
                    elif patch_focus:
                        positions, scale = patch_focus
                        with frame_region(positions, patch_window) as values:
                            local = values[pixels].astype(np.float32) * ((len(selected) - 1) / scale)
                        dest[pixels] = np.interp(local, np.arange(len(selected)), selected) / (count - 1)
                    else:
                        dest[pixels] = np.nan
        del patch
        if report is not None:
            report(done, len(jobs))
    if depth is not None:
        focus_callback(depth, 1.0)
    return result
