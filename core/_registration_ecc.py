"""ECC stage budgeting, homography ECC alignment, and optical-flow stabilisation."""
from collections import OrderedDict
from contextlib import closing, nullcontext
from dataclasses import dataclass
import hashlib
import math
import os
import threading

import cv2
import numpy as np

from core._alignment_fingerprint import _JpegEccPreparation
from core.registration_errors import RejectedAlignmentFrame
from utils.logging_setup import get_logger, log_action
from utils.performance_profile import current as _profile

logger = get_logger(__name__)


def _ecc_resize_geometry(shape, downscale_width):
    h, w = shape[:2]
    scale = downscale_width / float(w) if w > downscale_width else 1.0
    return (round(h * scale), round(w * scale), scale) if scale < 1.0 else (h, w, scale)


def _ecc_solve_bytes(pixels):
    return (30 * 4 + 4) * pixels + 128 * 1024


@dataclass(frozen=True)
class _EccStageBudget:
    workers: int
    task_bytes: int
    prepare_bytes: int
    solve_bytes: int
    jpeg_inputs: dict[int, _JpegEccPreparation]
    accelerate_ecc: bool = True


def _plan_deferred_ecc(images, downscale_width, accelerate_ecc, preference, thread_count,
                       should_cancel, *, alignment_roi=None):
    from core import registration as _reg
    from core._alignment_fingerprint import _unrepaired
    from core.openfocus_alignment import _hash_scratch_bytes, _is_bgr_rev
    from core.resource_policy import cpu_capacity, probe_resources, ram_ceiling, require_memory
    from core.source_frames import SourceFrame, frame_resolution_bytes, is_direct_rgb_tiff

    if accelerate_ecc:
        from core._ecc_area_gpu import _AXIS, _TILE_ROWS

    max_pixels = prepare_bytes = prepare_bytes_cpu = 0
    jpeg_inputs = {}
    # A region is cut from the decoded photo and then scaled to the working width by itself.
    region = (None if alignment_roi is None
              else _reg.normalize_alignment_roi(alignment_roi, images[0].shape)[2:][::-1])
    for frame in images:
        _reg._check_cancel(should_cancel)
        h, w, scale = _ecc_resize_geometry(region or frame.shape, downscale_width)
        pixels = max(1, h) * max(1, w)
        max_pixels = max(max_pixels, pixels)
        source = _unrepaired(frame)
        jpeg = None if alignment_roi is not None else _reg._plan_jpeg_ecc(source, downscale_width)
        if jpeg is not None:
            jpeg_inputs[id(source)] = jpeg
            req = max(jpeg.workspace_bytes, 2 * pixels + 64 * 1024)
            prepare_bytes = max(prepare_bytes, req)
            prepare_bytes_cpu = max(prepare_bytes_cpu, req)
            continue
        channels = frame.shape[2] if frame.ndim == 3 else 1
        itemsize = frame.dtype.itemsize
        decode = frame_resolution_bytes(frame)
        decoded = frame.nbytes if decode else 0
        packed = (0 if ((isinstance(frame, np.ndarray) and (frame.flags.c_contiguous or _is_bgr_rev(frame)))
                        or (type(frame) is SourceFrame and frame._rgb_tiff_offset is None)
                        or (is_direct_rgb_tiff(frame) and frame._rgb_tiff_offset % frame.dtype.alignment == 0))
                  else frame.nbytes)
        color, gray = pixels * channels * itemsize, pixels * itemsize
        prepare = max(decode, decoded + _hash_scratch_bytes(frame), 2 * gray + 64 * 1024)
        if scale < 1.0:
            resize_scratch = 32 * (sum(frame.shape[:2]) + h + w * channels)
            prepare_cpu = max(prepare, decoded + packed + color + resize_scratch, color + gray)
            if accelerate_ecc and frame.dtype == np.uint8:
                stripe_src_rows = min(frame.shape[0], math.ceil(_TILE_ROWS / max(scale, 1e-6)) + 2)
                gpu_stripe = (min(frame.nbytes, stripe_src_rows * frame.shape[1] * channels * itemsize)
                              + min(color, _TILE_ROWS * w * channels * itemsize) + _AXIS.itemsize * (h + w))
                resize_scratch = max(resize_scratch, gpu_stripe)
            prepare = max(prepare, decoded + packed + color + resize_scratch, color + gray)
        else:
            prepare_cpu = prepare = max(prepare, decoded + packed + gray)
        prepare_bytes = max(prepare_bytes, prepare)
        prepare_bytes_cpu = max(prepare_bytes_cpu, prepare_cpu)

    gray_bytes, solve_bytes = 6 * max_pixels, _ecc_solve_bytes(max_pixels)
    snapshot = probe_resources()
    ceiling_ram = ram_ceiling(snapshot)
    if (accelerate_ecc and 2 * gray_bytes + max(prepare_bytes, solve_bytes) > ceiling_ram
            and 2 * gray_bytes + max(prepare_bytes_cpu, solve_bytes) <= ceiling_ram):
        accelerate_ecc = False
        prepare_bytes = prepare_bytes_cpu
    ram = require_memory(2 * gray_bytes + max(prepare_bytes, solve_bytes), snapshot)
    ceiling = cpu_capacity(snapshot, preference)
    if thread_count is not None and thread_count > 0:
        ceiling = min(ceiling, int(thread_count))
    workers = max(1, min(ceiling, len(images) - 1,
                         (ram - gray_bytes) // (solve_bytes + gray_bytes),
                         (ram - gray_bytes - prepare_bytes) // gray_bytes))
    if not jpeg_inputs and any(getattr(_unrepaired(f), 'raw_sensor_shape', ()) or getattr(f, 'linear_metadata', None) is not None
                               for f in images):
        workers = min(_reg.raw_worker_limit(), workers)
    task_bytes = ram - (workers + 1) * gray_bytes
    log_action('registration_plan', method='ecc', frames=len(images), shape=images[0].shape,
               workers=workers, native_threads=1, ram_budget=ram, vram_budget=0,
               gpu_requested=False, accelerated_resize_requested=accelerate_ecc,
               prepare_bytes=prepare_bytes, solve_bytes=solve_bytes,
               retained_gray_bytes=(workers + 1) * gray_bytes, reduced_jpeg_frames=len(jpeg_inputs))
    return _EccStageBudget(workers, task_bytes, prepare_bytes, solve_bytes, jpeg_inputs, accelerate_ecc)


def _can_relax_ecc_scale(pair_inverse, composed, shape, center):
    from core import registration as _reg
    if _reg.validate_transform_bounds(pair_inverse, shape, max_scale_change=1.0, center=center):
        return False
    try:
        inverse = np.linalg.inv(composed)
    except np.linalg.LinAlgError:
        return False
    if not np.all(np.isfinite(inverse)) or abs(inverse[2, 2]) < 1e-12:
        return False
    h, w = shape
    px, py = inverse[2, :2] / inverse[2, 2]
    if min(1 + px * w, 1 + py * h, 1 + px * w + py * h) <= 1e-6:
        return False
    top, bottom, left, right = _reg._compute_valid_region_from_transforms((inverse,), shape, margin=0)
    return bottom > top and right > left and (bottom - top) * (right - left) >= h * w * 0.20


def _align_ecc_impl(
    input_source, output_path=None, img_filenames=None, downscale_width=1000,
    thread_count: int = 4, should_cancel=None, use_gpu: bool = False,
    failure_policy='continue', *, defer_warps=False, plan_callback=None,
    accelerate_ecc=True, stage_budget=None, dispatch_callback=None,
    progress_callback=None, alignment_roi=None,
    max_shift_x_ratio=None, max_shift_y_ratio=None,
    max_rotation_deg=None, max_scale_change=None,
    auto_crop=True, interpolation='lanczos', recovery_report=None,
    iterations=50, epsilon=1e-4, compute_digest=True,
):
    """基于 ECC (增强相关系数) 的高精度图像栈对齐算法"""
    from core import registration as _reg
    from core._alignment_fingerprint import _unrepaired

    _reg.interpolation_flag(interpolation)
    images = input_source
    if len(images):
        _reg._report_reference('ecc')
    if len(images) < 2:
        return images

    accelerate_resize = accelerate_ecc and (stage_budget is None or stage_budget.accelerate_ecc)
    area_gpu = None
    if accelerate_resize:
        from core._ecc_area_gpu import ExactAreaGpu
        area_gpu = ExactAreaGpu(should_cancel=should_cancel)

    h_orig, w_orig = images[0].shape[:2]
    roi = _reg.normalize_alignment_roi(alignment_roi, (h_orig, w_orig))
    roi_center = (roi[0] + roi[2] / 2.0, roi[1] + roi[3] / 2.0) if roi is not None else None
    H_global = np.eye(3, dtype=np.float32)
    H_matrices = [np.eye(3, dtype=np.float32)]
    criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, iterations, epsilon)

    ecc_native = pyr_builder = pyr_solver = None
    use_pyr_reuse = False
    if _reg.cv2.findTransformECC is _reg._ORIGINAL_FIND_TRANSFORM_ECC:
        ecc_native = _reg._load_ecc_native()
        if ecc_native is not None:
            from core._ecc_native import (
                build_ecc_pyramid as _build_ecc_pyramid,
                find_transform_ecc_homography as _default_ecc_native,
                find_transform_ecc_homography_pyramids as _solve_ecc_pyramids,
            )
            if ecc_native is _default_ecc_native:
                use_pyr_reuse = True
                pyr_builder, pyr_solver = _build_ecc_pyramid, _solve_ecc_pyramids

    recent_pairs = OrderedDict() if len(images) > 2 else None
    recent_pairs_lock = threading.Lock()
    from core.frame_resolution_cache import within_retention_limit
    large_stack = not within_retention_limit(images)
    need_identity = defer_warps or plan_callback is not None

    def _gpu_stage1(pixels, target_h, target_w, *, is_rgb=False):
        """Device-resident ECC pyramid for ``pixels``, or None when it cannot run."""
        if not (use_gpu and use_pyr_reuse):
            return None
        if pixels.dtype not in (np.uint8, np.uint16):
            return None
        from core import _ecc_gpu
        if not _ecc_gpu.gpu_available():
            return None
        from core.openfocus_alignment import _is_bgr_rev
        coeffs = (0.299, 0.587, 0.114) if (is_rgb and pixels.ndim == 3 and pixels.shape[2] >= 3) else None
        if coeffs is None and pixels.ndim == 3 and pixels.shape[2] >= 3 and _is_bgr_rev(pixels):
            pixels = pixels[..., ::-1]
            coeffs = (0.299, 0.587, 0.114)
        try:
            return _ecc_gpu.stage1_pyramid(
                pixels, out_w=int(target_w), out_h=int(target_h), coeffs=coeffs)
        except Exception:
            logger.debug('ECC GPU stage1 failed; using the CPU preprocess', exc_info=True)
            return None

    def preprocess(photo):
        from core._alignment_fingerprint import _build_descriptor_source_fingerprint, _ecc_prepare_direct_tiff
        from core.openfocus_alignment import _is_bgr_rev
        from core.raw_proxy import decode_raw_luma_proxy

        # A repaired photo is measured on the same reduced copy as the photo itself.
        source = _unrepaired(photo)
        repaired = source is not photo
        jpeg = None if roi is not None else (
            stage_budget.jpeg_inputs.get(id(source)) if stage_budget is not None
            else _reg._plan_jpeg_ecc(source, downscale_width))
        if jpeg is not None:
            pixels, identity = _reg._decode_jpeg_ecc(
                source, jpeg, should_cancel, want_identity=need_identity and not repaired, compute_digest=compute_digest)
            if repaired and need_identity:
                identity = _build_descriptor_source_fingerprint(photo)
            scale = jpeg.scale
        elif (direct_prep := _ecc_prepare_direct_tiff(
                photo, roi, downscale_width, _gpu_stage1, _ecc_resize_geometry,
                _reg._registration_gray, should_cancel,
                need_identity=need_identity, compute_digest=compute_digest)) is not None:
            kind, payload, scale, identity = direct_prep
            if kind == 'device':
                return payload, scale, None, identity
            pixels = payload
        else:
            raw_proxy = None
            raw_target_w = (downscale_width if roi is None
                            else max(1, int(round(w_orig * downscale_width / float(roi[2])))))
            if (roi is None or roi[2] > downscale_width) and w_orig > raw_target_w:
                raw_proxy = decode_raw_luma_proxy(source, raw_target_w, dtype=np.uint16, should_cancel=should_cancel)
            if raw_proxy is not None:
                if repaired:
                    identity = _build_descriptor_source_fingerprint(photo) if need_identity else None
                else:
                    _, identity = _reg._resolve_with_identity(
                        source, should_cancel, large_stack=large_stack,
                        need_pixels=False, want_identity=need_identity, compute_digest=compute_digest)
                if roi is not None:
                    pixels = _reg._crop_proxy_roi(raw_proxy, roi, w_orig, h_orig)
                    target_h, target_w, scale = _ecc_resize_geometry(roi[2:][::-1], downscale_width)
                else:
                    pixels = raw_proxy
                    target_h, target_w, scale = _ecc_resize_geometry(source.shape, downscale_width)
                if pixels.shape[:2] != (target_h, target_w):
                    device = _gpu_stage1(pixels, target_h, target_w)
                    if device is not None:
                        return device, scale, None, identity
                    pixels = cv2.resize(pixels, (target_w, target_h), interpolation=cv2.INTER_AREA)
            else:
                pixels, identity = _reg._resolve_with_identity(
                    photo, should_cancel, large_stack=large_stack, area_gpu=area_gpu,
                    want_identity=need_identity, compute_digest=compute_digest,
                )
                is_rgb = False
                if roi is not None:
                    rx, ry, rw, rh = roi
                    pixels = pixels[ry:ry + rh, rx:rx + rw]
                target_height, _, scale = _ecc_resize_geometry(pixels.shape, downscale_width)
                if scale < 1.0:
                    device = _gpu_stage1(pixels, target_height, downscale_width)
                    if device is not None:
                        return device, scale, None, identity
                    resized = (
                        area_gpu.resize(pixels, (downscale_width, target_height))
                        if (area_gpu is not None and target_height > 0
                            and target_height / pixels.shape[0] == scale
                            and pixels.dtype == np.uint8 and pixels.shape[0] * pixels.shape[1] >= 16_000_000)
                        else None
                    )
                    if resized is not None:
                        pixels = resized
                    else:
                        is_rgb = _is_bgr_rev(pixels)
                        if is_rgb:
                            pixels = pixels[..., ::-1]
                        if pixels.dtype == np.float16:
                            pixels = pixels.astype(np.float32)
                        pixels = cv2.resize(pixels, (0, 0), fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
                    del resized
                pixels = _reg._registration_gray(pixels, is_rgb=is_rgb)
        device = _gpu_stage1(pixels, pixels.shape[0], pixels.shape[1])
        if device is not None:
            return device, scale, None, identity
        native_blur = getattr(_reg, "of_ecc_blur5_norm_f32", None)
        if (native_blur is not None and pixels.ndim == 2
                and pixels.dtype in (np.uint8, np.uint16)
                and pixels.strides[1] == pixels.itemsize):
            gray = np.empty(pixels.shape, dtype=np.float32)
            if native_blur(pixels, gray) != 0:
                gray = np.divide(
                    cv2.GaussianBlur(pixels, (5, 5), 0),
                    65535.0 if pixels.dtype == np.uint16 else 255.0,
                    dtype=np.float32,
                )
            del pixels
        else:
            pixels = cv2.GaussianBlur(pixels, (5, 5), 0)
            gray = np.divide(
                pixels, 65535.0 if pixels.dtype == np.uint16 else 255.0, dtype=np.float32
            )
            del pixels
        if recent_pairs is None:
            key = None
        else:
            key = (gray.shape, hashlib.blake2b(memoryview(gray), digest_size=16).digest())
        return (pyr_builder(gray) if use_pyr_reuse else gray), scale, key, identity

    warm_warp = [None]
    logger.info("Aligning %d images using ECC (Parallel Optimized)...", len(images))
    max_workers = _reg._worker_count(thread_count)
    source_identities = []

    def _compute_pair_transform(pair):
        idx, prev_gray, curr_gray, scale_factor, previous_key, current_key = pair
        key = previous_key, current_key
        cacheable = recent_pairs is not None and previous_key is not None and current_key is not None
        if cacheable:
            with recent_pairs_lock:
                cached = recent_pairs.get(key)
                if cached is not None:
                    recent_pairs.move_to_end(key)
                    return cached
        cc = warp_matrix = None
        try:
            if use_pyr_reuse:
                from fusion_methods._openfocus_gpu_base import GpuError
                from core._ecc_gpu import DevicePyramid
                if isinstance(prev_gray, DevicePyramid) and isinstance(curr_gray, DevicePyramid):
                    from core._ecc_native import _scale_homography
                    from core._ecc_gpu import find_transform_ecc_homography_device_gpu
                    warm = warm_warp[0] if max_workers == 1 else None
                    device_init = None
                    if warm is not None and np.all(np.isfinite(warm)) and abs(warm[2, 2]) > 1e-9:
                        ch, cw = prev_gray.level_shape(len(prev_gray) - 1)
                        h0, w0 = prev_gray.shape
                        device_init = _scale_homography(warm / warm[2, 2], cw / float(w0), ch / float(h0))
                    try:
                        cc, warp_matrix = find_transform_ecc_homography_device_gpu(
                            prev_gray, curr_gray, max_iter=iterations, eps=epsilon,
                            W_coarsest_init=device_init)
                    except GpuError:
                        cc = warp_matrix = None
                    if cc is None or warp_matrix is None:
                        cc, warp_matrix = pyr_solver(
                            prev_gray.host_levels(),
                            curr_gray.host_levels(),
                            max_iter=iterations, eps=epsilon,
                            num_threads=max_workers if len(images) == 2 else 1,
                            fast=True, use_gpu=use_gpu, w_init=warm)
                else:
                    cc, warp_matrix = pyr_solver(
                        prev_gray.host_levels() if isinstance(prev_gray, DevicePyramid) else prev_gray,
                        curr_gray.host_levels() if isinstance(curr_gray, DevicePyramid) else curr_gray,
                        max_iter=iterations, eps=epsilon,
                        num_threads=max_workers if len(images) == 2 else 1,
                        fast=True, use_gpu=use_gpu,
                        w_init=warm_warp[0] if (max_workers == 1 and use_gpu) else None)
            elif ecc_native is not None:
                cc, warp_matrix = ecc_native(prev_gray, curr_gray, max_iter=iterations, eps=epsilon)
            if cc is None or warp_matrix is None:
                _reg._check_cancel(should_cancel)
                tpl_full = prev_gray[0] if use_pyr_reuse else prev_gray
                src_full = curr_gray[0] if use_pyr_reuse else curr_gray
                cc, warp_matrix = _reg.cv2.findTransformECC(
                    tpl_full, src_full, np.eye(3, 3, dtype=np.float32),
                    cv2.MOTION_HOMOGRAPHY, criteria, None, 1,
                )
            if warp_matrix is None or cc is None or not np.isfinite(cc):
                if failure_policy == 'fail':
                    raise RejectedAlignmentFrame('ECC', idx, 'ECC failed to converge')
                return None, None
            if max_workers == 1 and use_gpu and warp_matrix is not None:
                warm_warp[0] = np.array(warp_matrix, dtype=np.float64, copy=True)
            warp_matrix[0, 2] /= scale_factor
            warp_matrix[1, 2] /= scale_factor
            warp_matrix[2, 0] *= scale_factor
            warp_matrix[2, 1] *= scale_factor
            if roi is not None:
                warp_matrix = _reg.conjugate_roi_matrix(warp_matrix, roi[0], roi[1])
        except cv2.error as exc:
            _reg._check_cancel(should_cancel)
            if recovery_report is not None and exc.code not in (None, cv2.Error.StsNoConv):
                raise
            if failure_policy == 'fail':
                raise RejectedAlignmentFrame('ECC', idx, 'ECC failed to converge') from exc
            return None, None
        result = warp_matrix, cc
        if cacheable and cc is not None and np.isfinite(cc):
            with recent_pairs_lock:
                recent_pairs[key] = result
                recent_pairs.move_to_end(key)
                if len(recent_pairs) > 32:
                    recent_pairs.popitem(last=False)
        return result

    lazy_warps = accelerate_ecc and any(
        isinstance(getattr(frame, 'processor', None), _reg.PerspectiveWarp) for frame in images)
    with closing(area_gpu) if area_gpu is not None else nullcontext(), \
            _reg.deferred_ecc_warp_accelerator(lazy_warps) as estimate_warp:
        if max_workers == 1:
            profile = _profile()

            def _prepare_seq(image):
                _reg._check_cancel(should_cancel)
                with _reg.deferred_warp_threads(1):
                    if profile.enabled:
                        with profile.stage('registration.prepare'):
                            res = preprocess(image)
                    else:
                        res = preprocess(image)
                _reg._check_cancel(should_cancel)
                return res

            from core._alignment_fingerprint import _close_device_item
            pair_transforms = []
            prev_data, scale_factor, prev_key, identity = _prepare_seq(images[0])
            source_identities.append(identity)
            curr_data = None
            try:
                for idx, image in enumerate(images[1:], 1):
                    curr_data, _, curr_key, identity = _prepare_seq(image)
                    source_identities.append(identity)
                    pair = (idx, prev_data, curr_data, scale_factor, prev_key, curr_key)
                    _reg._check_cancel(should_cancel)
                    if profile.enabled:
                        with profile.stage('registration.estimate'):
                            transform = _compute_pair_transform(pair)
                    else:
                        transform = _compute_pair_transform(pair)
                    _reg._check_cancel(should_cancel)
                    pair_transforms.append(transform)
                    if progress_callback is not None:
                        progress_callback(len(pair_transforms), len(images) - 1)
                        _reg._check_cancel(should_cancel)
                    _close_device_item(prev_data)
                    prev_data, prev_key, curr_data = curr_data, curr_key, None
            finally:
                _close_device_item(prev_data)
                _close_device_item(curr_data)
        else:
            scale_of = []
            ecc_workers = _reg._cap_raw_workers([_unrepaired(image) for image in images], max_workers, downscale_width, roi, is_luma=True)

            def _prepare_frame(image):
                with _reg.deferred_warp_threads(1):
                    return preprocess(image)

            pair_transforms, prepared_identities = _reg._prepare_and_estimate_pairs(
                images, _prepare_frame,
                lambda idx, prev, curr: _compute_pair_transform(
                    (idx, prev[0], curr[0], scale_of[0], prev[2], curr[2])),
                ecc_workers, should_cancel,
                on_prepared=lambda index, prep: scale_of.append(prep[1]) if index == 0 else None,
                budget=stage_budget, progress_callback=progress_callback,
            )
            source_identities.extend(prepared_identities)

        if area_gpu is not None:
            log_action('registration_ecc_resize', device=area_gpu.device_name or 'CPU',
                       gpu_resizes=area_gpu.frames_resized, frames=len(images))
    if estimate_warp is not None and estimate_warp.gpu_warps:
        log_action('registration_estimate_warp', method='ecc', device=estimate_warp.device_name,
                   gpu_warps=estimate_warp.gpu_warps, cpu_warps=estimate_warp.cpu_warps)

    trajectory_failed = False
    for idx, (warp_matrix, cc) in enumerate(pair_transforms, start=1):
        _reg._check_cancel(should_cancel)
        bound_reason = 'ECC failed to converge' if cc is None else None
        scale_relaxed = False
        if bound_reason is None:
            local_3x3 = warp_matrix
            try:
                pair_inv = np.linalg.inv(local_3x3.astype(np.float64))
            except np.linalg.LinAlgError:
                pair_inv = None
            bound_reason = (
                _reg.validate_transform_bounds(
                    pair_inv, (h_orig, w_orig),
                    max_shift_x_ratio=max_shift_x_ratio, max_shift_y_ratio=max_shift_y_ratio,
                    max_rotation_deg=max_rotation_deg, max_scale_change=max_scale_change, center=roi_center,
                ) if pair_inv is not None else 'motion outside limits'
            )
            if (recovery_report is not None and bound_reason == 'scale change outside limits'
                    and max_scale_change > 0 and cc >= 0.65
                    and _can_relax_ecc_scale(pair_inv, local_3x3 @ H_global, (h_orig, w_orig), roi_center)):
                scale_relaxed, bound_reason = True, None
        if bound_reason is not None:
            if failure_policy == 'fail':
                raise RejectedAlignmentFrame('ECC', idx, bound_reason)
            logger.warning("ECC frame %d fell back (%s). Assuming no motion.", idx + 1, bound_reason)
            H_inv = H_matrices[-1]
        else:
            H_global = local_3x3 @ H_global
            H_inv = np.linalg.inv(H_global)
        H_matrices.append(H_inv)

        reason = bound_reason or ('reference alignment fell back' if trajectory_failed else None)
        trajectory_failed = trajectory_failed or bound_reason is not None
        status = 'fallback' if reason else 'aligned'
        details = {'reference_index': idx - 1, 'transform': H_inv}
        if cc is not None and bound_reason is None:
            details['quality'] = float(cc)
        if reason is not None:
            details['reason'] = reason
        if scale_relaxed:
            details['scale_limit_relaxed'] = True
        _reg._report_alignment(idx, 'ecc', status, **details)
        if recovery_report is not None and (bound_reason is not None or scale_relaxed):
            recovery_report.append({'frame_index': idx, 'method': 'ecc', 'status': status,
                                    **{k: v for k, v in details.items() if k != 'transform'}})
            log_action('registration.ecc_recovery', frame_number=idx + 1,
                       scale_limit_relaxed=scale_relaxed, reason=bound_reason, quality=cc)

    bounds, dsize, T_crop, do_crop = _reg._resolve_crop_geometry(H_matrices, (h_orig, w_orig), auto_crop)
    target_w, target_h = dsize

    HAS_CUPY = False
    cp = None
    if use_gpu:
        try:
            import cupy as cp
            import cupyx.scipy.ndimage
            from core.resource_policy import ResourceLimitError, ResourceSnapshot, vram_budget
            free, total = cp.cuda.runtime.memGetInfo()
            budget = vram_budget(ResourceSnapshot(free_vram=int(free), total_vram=int(total), device_kind="CUDA"))
            if target_h * target_w * 192 + max(image.nbytes for image in images) > budget:
                raise ResourceLimitError("Insufficient VRAM for explicit CuPy alignment")
            HAS_CUPY = True
            logger.info("Explicit CuPy alignment uses linear interpolation.")
        except ImportError as error:
            raise RuntimeError("Explicit CuPy alignment backend is unavailable") from error

    resize_info = {
        'resize_accelerator': area_gpu.device_name if area_gpu and area_gpu.frames_resized else None,
        'resize_fallback': bool((not HAS_CUPY and accelerate_ecc and not accelerate_resize)
                                or (area_gpu and area_gpu.fell_back)),
    }
    if defer_warps:
        log_action('registration_warp_deferred', method='ecc', frames=len(images), shape=(target_h, target_w))
    elif HAS_CUPY:
        log_action('registration_warp', method='ecc', provider='CuPy', device='CUDA',
                   shape=(target_h, target_w), frames=len(images), gpu_requested=True)

    if not HAS_CUPY:
        aligned_images, warp, warp_device = _reg._warp_and_save_perspective(
            images, H_matrices, bounds, dsize, T_crop, do_crop, max_workers, should_cancel,
            defer_warps, 'ecc', source_identities, plan_callback, interpolation,
            accelerate_ecc, output_path, img_filenames,
        )
        if not defer_warps or output_path:
            log_action('registration_warp', method='ecc', device=warp_device,
                       provider='OpenCL' if warp_device != 'CPU' else 'OpenCV',
                       shape=(target_h, target_w), frames=len(images), gpu_requested=accelerate_ecc,
                       gpu_warps=warp.gpu_warps if warp is not None else 0)
        if dispatch_callback is not None:
            dispatch_callback('ecc', estimation='CPU', warp=warp_device, **resize_info)
        return aligned_images

    def warp_task(args):
        from core.source_frames import resolve_frame
        img, H = args
        img = resolve_frame(img, should_cancel=should_cancel)
        H_final = T_crop @ H if do_crop else H
        img_gpu = cp.asarray(img)
        y_grid, x_grid = cp.meshgrid(cp.arange(target_h), cp.arange(target_w), indexing='ij')
        coords = cp.stack([x_grid, y_grid, cp.ones_like(x_grid)]).reshape(3, -1)
        src_coords = cp.asarray(np.linalg.inv(H_final)) @ coords
        divisor = cp.where(cp.abs(src_coords[2]) < 1e-10, 1e-10, src_coords[2])
        src_x, src_y = (src_coords[0] / divisor).reshape(target_h, target_w), (src_coords[1] / divisor).reshape(target_h, target_w)
        planes = (img_gpu,) if img.ndim == 2 else (img_gpu[:, :, c] for c in range(img.shape[2]))
        channels = [cupyx.scipy.ndimage.map_coordinates(p, cp.stack([src_y, src_x]), order=1, mode='constant', cval=0)
                    for p in planes]
        return cp.asnumpy(channels[0] if len(channels) == 1 else cp.stack(channels, axis=2)).astype(img.dtype)

    with _reg._bounded_registration_map(warp_task, zip(images, H_matrices), 1, should_cancel, stage='registration.warp') as results:
        aligned_images = [_reg.store_frame(image) for image in results]
    _reg._save_registration(aligned_images, output_path, img_filenames, should_cancel)
    if dispatch_callback is not None:
        dispatch_callback('ecc', estimation='CPU', warp='CUDA (CuPy)', **resize_info)
    return aligned_images


def _stabilisation_impl(input_source, output_path=None, filenames=None):
    """Stabilize images from directory path or image list."""
    from core import registration as _reg
    img_filenames = filenames
    if isinstance(input_source, str):
        from utils.image_utils import imread_unicode
        img_paths = _reg._list_image_paths(input_source)
        images = [imread_unicode(p, cv2.IMREAD_COLOR) for p in img_paths]
        img_filenames = [os.path.basename(p) for p in img_paths]
    else:
        images = input_source

    n_frames = len(images)
    h, w = images[0].shape[:2]
    prev_gray = images[0] if images[0].ndim == 2 else cv2.cvtColor(images[0], cv2.COLOR_BGR2GRAY)
    transforms = np.zeros((n_frames, 3), np.float32)
    feature_params = dict(maxCorners=200, qualityLevel=0.01, minDistance=30, blockSize=3)
    lk_params = dict(winSize=(15, 15), maxLevel=2, criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 10, 0.03))

    for i in range(n_frames - 1):
        curr = images[i + 1]
        curr_gray = curr if curr.ndim == 2 else cv2.cvtColor(curr, cv2.COLOR_BGR2GRAY)
        prev_pts = cv2.goodFeaturesToTrack(prev_gray, **feature_params)
        if prev_pts is not None:
            curr_pts, status, _ = cv2.calcOpticalFlowPyrLK(prev_gray, curr_gray, prev_pts, None, **lk_params)
            idx = status.ravel() == 1
            prev_pts, curr_pts = prev_pts[idx], curr_pts[idx]
            m = cv2.estimateAffinePartial2D(prev_pts, curr_pts)[0] if len(prev_pts) >= 4 else None
            if m is not None:
                transforms[i] = [m[0, 2], m[1, 2], np.arctan2(m[1, 0], m[0, 0])]
                prev_gray = curr_gray
                continue
        if i > 0:
            transforms[i] = transforms[i - 1]
    transforms[-1] = transforms[-2]

    radius = 30
    trajectory = np.cumsum(transforms, axis=0)
    smoothed = np.copy(trajectory)
    kernel = np.ones(2 * radius + 1) / (2 * radius + 1)
    padding = np.pad(trajectory, ((radius, radius), (0, 0)), 'edge')
    for i in range(3):
        smoothed[:, i] = np.convolve(padding[:, i], kernel, mode='valid')
    difference = smoothed - trajectory

    stabilized_images = []
    T = cv2.getRotationMatrix2D((w / 2, h / 2), 0, 1.04)
    if output_path:
        os.makedirs(output_path, exist_ok=True)
    for i, frame in enumerate(images):
        dx, dy, da = difference[i]
        m = np.array([[np.cos(da), -np.sin(da), dx], [np.sin(da), np.cos(da), dy]], dtype=np.float32)
        warped = cv2.warpAffine(cv2.warpAffine(frame, m, (w, h)), T, (w, h))
        stabilized_images.append(_reg.store_frame(warped))
        if output_path:
            from utils.image_utils import imwrite_auto
            name = img_filenames[i] if img_filenames else f'frame_{i:04d}.png'
            imwrite_auto(os.path.join(output_path, name), warped, exif=b'')
    return stabilized_images
