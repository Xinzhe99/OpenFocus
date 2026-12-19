import os
from typing import List, Sequence, Tuple, Union

import cv2
import numpy as np

from core.frame_storage import create_frame, frame_region
from fusion_methods._cpu_common import (
    check_cancel as _check_cancel_fn, monotonic_progress, resolve_uncached, run_bounded_window, try_gpu_fuse,
)
from utils.image_utils import fuse_output_dtype

ArraySource = Sequence[np.ndarray]
_ORIGINAL_CVT_COLOR, _DCT_OPENCL_MIN_EDGE = cv2.cvtColor, 8

def _ensure_color_image(image: np.ndarray) -> np.ndarray:
    if image is None:
        raise ValueError("Input image is None")
    from core.source_frames import resolve_frame
    image = resolve_frame(image)
    if image.ndim == 2:
        return cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    if image.ndim == 3 and image.shape[2] == 4:
        return cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)
    if image.ndim == 3 and image.shape[2] == 3:
        return image
    raise ValueError(f"Unsupported image shape: {image.shape}")

def _collect_images_from_folder(source_folder: str, check_cancel=None) -> Tuple[List[np.ndarray], List[str]]:
    from fusion_methods.openfocus_ab import _collect_directory_sources
    if not os.path.isdir(source_folder):
        if check_cancel is not None:
            check_cancel()
        return [], []
    return _collect_directory_sources(source_folder, check_cancel)

def _normalize_image_stack(images: Sequence[np.ndarray], check_cancel=None) -> Tuple[List[np.ndarray], Tuple[int, int]]:
    target_h, target_w = images[0].shape[:2]
    if min(target_h, target_w) < 1:
        raise ValueError('Empty image dimensions')
    from core.source_frames import process_frame
    normalized = []
    for img in images:
        if check_cancel is not None:
            check_cancel()
        if getattr(img, "ndim", 0) == 3 and img.shape == (target_h, target_w, 3):
            normalized.append(img)
            continue

        def prepare(image):
            image = _ensure_color_image(image)
            return cv2.resize(image, (target_w, target_h), interpolation=cv2.INTER_LINEAR) if image.shape[:2] != (target_h, target_w) else image

        normalized.append(process_frame(img, prepare, shape=(target_h, target_w, 3), should_cancel=check_cancel))
    return normalized, (target_h, target_w)

def _contiguous_kernel_input(arr):
    """Native kernels index raw buffers; negative-stride views must be copied."""
    return arr if arr.flags.c_contiguous else np.ascontiguousarray(arr)

def _load_kernels():
    from core.resource_policy import ResourceLimitError
    try:
        from fusion_methods import _dct_kernels
        return _dct_kernels
    except (ImportError, ResourceLimitError):
        return None

def _warmup_dct_kernels(kernels, normalized_images, block_size, out_dtype, use_fused_bgr):
    if kernels is None:
        return
    dummy_var, dummy_max = np.empty((1, 1), dtype=np.float32), np.full((1, 1), -1.0, dtype=np.float32)
    dummy_idx, dummy_dst, seen = np.zeros((1, 1), dtype=np.int32), np.zeros((1, 1, 3), dtype=out_dtype), set()
    for img in normalized_images:
        dt = np.dtype(img.dtype)
        if dt in seen:
            continue
        seen.add(dt)
        if dt == np.uint8:
            if use_fused_bgr:
                kernels.block_variance_bgr_u8(np.zeros((1, 1, 3), dtype=np.uint8), 1, 1, block_size, dummy_var)
            else:
                kernels.block_variance_u8(np.zeros((1, 1), dtype=np.uint8), 1, 1, block_size, dummy_var)
            kernels.copy_selected_blocks(np.zeros((1, 1, 3), dtype=np.uint8), dummy_idx, dummy_dst, 1, 1, block_size, 0, False)
        else:
            kernels.block_variance_f32(np.zeros((1, 1), dtype=np.float32), 1, 1, block_size, dummy_var)
            kernels.copy_selected_blocks(np.zeros((1, 1, 3), dtype=dt), dummy_idx, dummy_dst, 1, 1, block_size, 0, dt == np.uint16)
    kernels.argmax_update_blocks(dummy_var, dummy_max, dummy_idx, 0)

def dct_focus_stack_fusion(
    source: Union[str, ArraySource], output_path: str = None, block_size: int = 8, kernel_size: int = 7,
    thread_count: int = None, should_cancel=None, progress_callback=None, use_gpu: bool = False,
    device_callback=None, device_ingest=None, device_epilogue=None,
) -> np.ndarray:
    """DCT/spatial-variance focus stack fusion (Native C++17 CPU with OpenCL GPU option)."""
    from core.frame_storage import capture_scratch
    from fusion_methods.openfocus_ab import _require_fusion_frames

    check_cancel = lambda: _check_cancel_fn(should_cancel)  # noqa: E731
    check_cancel()
    kernel_size, block_size = kernel_size | 1, max(2, int(block_size))
    if isinstance(source, str):
        images, _ = _collect_images_from_folder(source, check_cancel=check_cancel)
    elif isinstance(source, (list, tuple)):
        images = [img for img in source if img is not None]
    else:
        raise TypeError("Source must be folder path or image list.")

    _require_fusion_frames(images)
    progress_callback = monotonic_progress(progress_callback)
    if use_gpu and min(images[0].shape[:2]) >= _DCT_OPENCL_MIN_EDGE:
        from fusion_methods._openfocus_gpu_dct import GpuDct
        kw = {'device_ingest': device_ingest} if device_ingest is not None else {}
        if (result := try_gpu_fuse(GpuDct, images, block_size, kernel_size, should_cancel=should_cancel,
                                   progress_callback=progress_callback, device_callback=device_callback, **kw)) is not None:
            if output_path:
                from utils.image_utils import imwrite_auto
                imwrite_auto(output_path, result)
            return result
    from fusion_methods._gpu_ingest_helper import require_streaming_device_path
    require_streaming_device_path(device_ingest, False, 'DCT')

    normalized_images, (orig_h, orig_w) = _normalize_image_stack(images, check_cancel=check_cancel)
    pad_h = ((orig_h + block_size - 1) // block_size) * block_size
    pad_w = ((orig_w + block_size - 1) // block_size) * block_size
    pad_rows, pad_cols, map_h, map_w = pad_h - orig_h, pad_w - orig_w, pad_h // block_size, pad_w // block_size
    kernels = _load_kernels()
    use_fused_bgr, scratch, count = kernels is not None and cv2.cvtColor is _ORIGINAL_CVT_COLOR, capture_scratch(), len(normalized_images)
    total_steps = count * 2
    if progress_callback is not None:
        progress_callback(0, total_steps)

    if thread_count is None:
        max_workers = min(8, max(1, os.cpu_count() or 1), count)
    else:
        try:
            max_workers = max(1, min(int(thread_count), count))
        except (TypeError, ValueError):
            max_workers = 1

    if max_workers == 1 and any(not isinstance(img, np.ndarray) for img in normalized_images) and orig_h * orig_w >= 1024 * 1024 and count >= 2:
        from core import resource_policy
        from fusion_methods._openfocus_execution import _current
        job = _current.get()
        if job is None or getattr(job, 'thread_count', None) != 1:
            snap = resource_policy.probe_memory()
            ceiling = resource_policy.ram_ceiling(snap) if snap.ram_known else 0
            headroom = max(0, ceiling - 768 * 1024 * 1024)
            admitted = min(min(6, max(1, (os.cpu_count() or 2) // 2)), count, int(headroom // max(1, int(normalized_images[0].nbytes) * 2)))
            if admitted > 1:
                max_workers = admitted

    out_dtype = fuse_output_dtype(normalized_images)
    if kernels is not None and max_workers > 1:
        _warmup_dct_kernels(kernels, normalized_images, block_size, out_dtype, use_fused_bgr)
    max_variance_map, best_index_map = np.full((map_h, map_w), -1.0, dtype=np.float32), np.zeros((map_h, map_w), dtype=np.int32)
    fused_image = create_frame((orig_h, orig_w, 3), out_dtype)
    fused_image[...] = 0

    def _copy_masked_blocks(source_layer, index_map, idx):
        if kernels is not None and source_layer.ndim == 3 and source_layer.shape[2] >= 3:
            is_u16 = source_layer.dtype == np.uint16
            src_arr = source_layer if (is_u16 or (out_dtype == np.uint8 and source_layer.dtype == np.uint8)) else source_layer.astype(np.float32, copy=False)
            kernels.copy_selected_blocks(_contiguous_kernel_input(src_arr), index_map, fused_image, orig_h, orig_w, block_size, idx, is_u16)
            return
        src = source_layer[:, :, :3] if (source_layer.ndim == 3 and source_layer.shape[2] == 4) else source_layer
        if src.dtype == np.uint16:
            src = src.astype(np.float32) * np.float32(255.0 / 65535.0)
        if src.ndim == 2:
            src = src[:, :, None]
        block_rows = max(1, 128 // block_size)
        for start in range(0, map_h, block_rows):
            check_cancel()
            stop = min(map_h, start + block_rows)
            sub = index_map[start:stop] == idx
            if not sub.any():
                continue
            y0, y1 = start * block_size, min(orig_h, stop * block_size)
            rows = slice(y0, y1)
            mask_full = np.repeat(np.repeat(sub, block_size, axis=0), block_size, axis=1)[:y1 - y0, :orig_w]
            np.copyto(fused_image[rows], src[rows], where=mask_full[:, :, None], casting='unsafe')

    def frame_variance(index):
        check_cancel()
        raw = resolve_uncached(normalized_images[index], should_cancel=should_cancel)
        check_cancel()
        with frame_region(raw) as image:
            if use_fused_bgr and image.dtype == np.uint8 and image.ndim == 3 and image.shape[2] >= 3:
                var_map = np.empty((map_h, map_w), dtype=np.float32)
                kernels.block_variance_bgr_u8(_contiguous_kernel_input(image), orig_h, orig_w, block_size, var_map)
                return var_map, raw
            gray = cv2.cvtColor(image, cv2.COLOR_BGRA2GRAY if image.shape[2] == 4 else cv2.COLOR_BGR2GRAY) if (image.ndim == 3 and image.shape[2] >= 3) else image
            if gray.dtype == np.uint16:
                gray = gray.astype(np.float32) * np.float32(255.0 / 65535.0)
            if kernels is not None:
                var_map = np.empty((map_h, map_w), dtype=np.float32)
                if gray.dtype == np.uint8:
                    kernels.block_variance_u8(_contiguous_kernel_input(gray), orig_h, orig_w, block_size, var_map)
                else:
                    kernels.block_variance_f32(
                        _contiguous_kernel_input(gray if gray.dtype == np.float32 else gray.astype(np.float32)),
                        orig_h, orig_w, block_size, var_map)
                del gray
                return var_map, raw
            if pad_rows or pad_cols:
                gray = cv2.copyMakeBorder(gray, 0, pad_rows, 0, pad_cols, cv2.BORDER_REPLICATE)
            gray_f32 = gray.astype(np.float32)
            del gray
            mean_val = cv2.resize(gray_f32, (map_w, map_h), interpolation=cv2.INTER_AREA)
            np.square(mean_val, out=mean_val)
            np.square(gray_f32, out=gray_f32)
            mean_sq = cv2.resize(gray_f32, (map_w, map_h), interpolation=cv2.INTER_AREA)
            del gray_f32
            mean_sq -= mean_val
            del mean_val
            return mean_sq, raw

    def reduce_variance(idx, var_map, raw=None, max_map=max_variance_map, best_map=best_index_map):
        if kernels is not None:
            kernels.argmax_update_blocks(var_map, max_map, best_map, idx)
        else:
            mask = var_map > max_map
            max_map[mask], best_map[mask] = var_map[mask], idx
        if raw is not None:
            with frame_region(raw) as pixels:
                _copy_masked_blocks(pixels, best_index_map, idx)
            del raw
        if progress_callback is not None:
            progress_callback(idx + 1, total_steps)

    if max_workers == 1:
        for idx in range(count):
            var_map, raw = frame_variance(idx)
            check_cancel()
            reduce_variance(idx, var_map, raw)
            del var_map, raw
    else:
        from core.registration import carry_warp_accelerator
        run_bounded_window(list(range(count)), max_workers, scratch, carry_warp_accelerator(frame_variance),
                           lambda idx, res: reduce_variance(idx, *res), check_cancel)

    del max_variance_map
    check_cancel()
    raw_index_map = best_index_map.copy()
    if kernel_size <= 1:
        final_index_map = best_index_map
    elif kernels is not None:
        tmp_map = np.empty_like(best_index_map)
        kernels.median_filter_i32(best_index_map, tmp_map, kernel_size)
        check_cancel()
        kernels.median_filter_i32(tmp_map, best_index_map, kernel_size)
        del tmp_map
        final_index_map = best_index_map
    else:
        from scipy.ndimage import median_filter
        filtered_map = median_filter(best_index_map, size=kernel_size, mode="nearest")
        del best_index_map
        check_cancel()
        final_index_map = median_filter(filtered_map, size=kernel_size, mode="nearest").astype(np.int32, copy=False)
        del filtered_map

    changed = final_index_map != raw_index_map
    dirty_frames = [int(v) for v in np.unique(final_index_map[changed])] if changed.any() else []
    patch_index_map = np.where(changed, final_index_map, -1).astype(np.int32, copy=False) if dirty_frames else None

    def _copy_layer(idx, source_layer):
        _copy_masked_blocks(source_layer, patch_index_map, idx)

    if not dirty_frames:
        if progress_callback is not None:
            progress_callback(total_steps, total_steps)
    elif max_workers == 1 or len(dirty_frames) <= 1:
        for idx in dirty_frames:
            check_cancel()
            raw = resolve_uncached(normalized_images[idx], should_cancel=should_cancel)
            check_cancel()
            with frame_region(raw) as source_layer:
                _copy_layer(idx, source_layer)
            del raw
        if progress_callback is not None:
            progress_callback(total_steps, total_steps)
    else:
        from core.registration import carry_warp_accelerator
        next_progress = 0

        def reconstruct_worker(idx):
            check_cancel()
            raw = resolve_uncached(normalized_images[idx], should_cancel=should_cancel)
            check_cancel()
            with frame_region(raw) as source_layer:
                _copy_layer(idx, source_layer)
            del raw
            return None

        def on_reconstruct(idx, source_layer):
            nonlocal next_progress
            if progress_callback is not None:
                while next_progress <= idx:
                    progress_callback(count + next_progress + 1, total_steps)
                    next_progress += 1

        run_bounded_window(dirty_frames, min(max_workers, len(dirty_frames)), scratch,
                           carry_warp_accelerator(reconstruct_worker), on_reconstruct, check_cancel)
        if progress_callback is not None:
            while next_progress < count:
                progress_callback(count + next_progress + 1, total_steps)
                next_progress += 1

    check_cancel()
    if device_callback is not None:
        device_callback('CPU')
    if output_path:
        from utils.image_utils import imwrite_auto
        imwrite_auto(output_path, fused_image)
    return fused_image
