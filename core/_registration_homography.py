"""Sequential homography alignment, OpenFocus alignment driver, and bounded registration pools."""
from collections import deque
from contextlib import contextmanager, nullcontext
import os
import threading

import cv2
import numpy as np

from core.frame_storage import capture_scratch, run_with_scratch
from core.registration_errors import RejectedAlignmentFrame
from utils.logging_setup import get_logger
from utils.performance_profile import current as _profile

logger = get_logger(__name__)


def _create_sift():
    from core import registration as _reg
    return cv2.SIFT_create(nfeatures=4000) if cv2.SIFT_create is _reg._ORIGINAL_SIFT_CREATE else cv2.SIFT_create()


def _sift_bytes(shape, downscale_width):
    """Peak memory of SIFT on a photo or region of ``shape`` at the working width."""
    from core import registration as _reg
    h, w, _scale = _reg._ecc_resize_geometry(shape, downscale_width)
    # SIFT doubles the image (4x the pixels) and keeps 6 blurred and 5 difference float32
    # images an octave: 4 * 4 * 11 * 4/3 = 235 bytes a pixel, 232-242 when measured.
    # The rest covers the photo itself, its descriptors and the allocator.
    return 256 * max(1, h) * max(1, w) + 8 * 1024 * 1024


def _align_homography_impl(
    input_source, output_path=None, img_filenames=None, downscale_width=1600,
    thread_count: int = 4, should_cancel=None, failure_policy='continue', *,
    defer_warps=False, plan_callback=None, dispatch_callback=None, accelerate_warp=True,
    alignment_roi=None, max_shift_x_ratio=None, max_shift_y_ratio=None,
    max_rotation_deg=None, max_scale_change=None, auto_crop=True, interpolation='lanczos',
):
    from core import registration as _reg

    _reg.interpolation_flag(interpolation)
    images = input_source
    num_images = len(images)
    if num_images:
        _reg._report_reference('homography')
    if num_images < 2:
        return images

    h_orig, w_orig = images[0].shape[:2]
    roi = _reg.normalize_alignment_roi(alignment_roi, (h_orig, w_orig))
    roi_center = (roi[0] + roi[2] / 2.0, roi[1] + roi[3] / 2.0) if roi is not None else None
    H_global, H_matrices = np.eye(3, dtype=np.float32), [np.eye(3, dtype=np.float32)]

    logger.info("Aligning %d images using Sequential Homography (Parallel Optimized)...", num_images)
    from core._alignment_fingerprint import _build_descriptor_source_fingerprint, _unrepaired
    from core.frame_resolution_cache import within_retention_limit
    large_stack = not within_retention_limit(images)

    def get_features_task(photo):
        from core.raw_proxy import decode_raw_rgb_proxy
        # A repaired photo is measured on the same reduced copy as the photo itself.
        source = _unrepaired(photo)
        proxy_gray = jpeg_identity = None
        if roi is None or roi[2] > downscale_width:
            proxy_target_w = downscale_width if roi is None else max(1, int(round(w_orig * downscale_width / float(roi[2]))))
            if w_orig > proxy_target_w:
                proxy_rgb = decode_raw_rgb_proxy(source, proxy_target_w, dtype=np.uint8, should_cancel=should_cancel)
                if proxy_rgb is not None:
                    proxy_gray = _reg._registration_gray(proxy_rgb)
                    del proxy_rgb
                elif (jpeg := _reg._plan_jpeg_ecc(source, proxy_target_w)) is not None:
                    proxy_gray, jpeg_identity = _reg._decode_jpeg_ecc(
                        source, jpeg, should_cancel, want_identity=source is photo)
        if proxy_gray is not None:
            if source is not photo:
                jpeg_identity = _build_descriptor_source_fingerprint(photo)
            elif jpeg_identity is None:
                _, jpeg_identity = _reg._resolve_with_identity(source, should_cancel, large_stack=large_stack, clamp_threads=True, need_pixels=False)
            if roi is not None:
                gray = _reg._crop_proxy_roi(proxy_gray, roi, w_orig, h_orig)
                scale = gray.shape[1] / float(roi[2])
            else:
                gray = proxy_gray
                scale = proxy_gray.shape[1] / float(w_orig)
            kps, des = _create_sift().detectAndCompute(gray, None)
            return kps, des, scale, jpeg_identity

        img, identity = _reg._resolve_with_identity(photo, should_cancel, large_stack=large_stack, clamp_threads=True)
        if roi is not None:
            rx, ry, rw, rh = roi
            img = img[ry:ry + rh, rx:rx + rw]
        if img.dtype == np.float16:
            img = img.astype(np.float32)
        w = img.shape[1]
        scale = downscale_width / float(w) if w > downscale_width else 1.0
        img_small = (cv2.resize(img, (0, 0), fx=scale, fy=scale, interpolation=cv2.INTER_LINEAR)
                     if scale < 1.0 else img)
        float_divisor = None
        if np.issubdtype(img_small.dtype, np.floating):
            maximum = float(np.max(img_small))
            float_divisor = maximum if maximum > 255.0 else (1.0 if maximum <= 1.0 else 255.0)
        gray = _reg._registration_gray(img_small)
        del img, img_small          # SIFT needs much memory of its own
        if gray.dtype != np.uint8:
            divisor = 65535.0 if gray.dtype == np.uint16 else (float_divisor if float_divisor is not None else 1.0)
            gray = (gray.astype(np.float32) / divisor * 255.0).round().clip(0, 255).astype(np.uint8)
        kps, des = _create_sift().detectAndCompute(gray, None)
        return kps, des, scale, identity

    max_workers, knn_chunk_rows = _reg._worker_count(thread_count), 1536
    aborted = threading.Event()
    match_pool = _reg.concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) if max_workers > 1 else None

    def _filter_chunk_pairs(chunk, offset):
        kept = []
        for match_pair in chunk:
            if len(match_pair) == 2 and match_pair[0].distance < 0.70 * match_pair[1].distance:
                if offset:
                    match_pair[0].queryIdx += offset
                kept.append(match_pair)
        return kept

    def _match_chunk(query_slice, offset, train_des):
        if aborted.is_set() or (should_cancel is not None and should_cancel()):
            return ()
        return _filter_chunk_pairs(cv2.BFMatcher(cv2.NORM_L2).knnMatch(query_slice, train_des, k=2), offset)

    def match_descriptors(curr_des, train_des):
        _reg._check_cancel(should_cancel)
        if aborted.is_set() or curr_des is None or train_des is None or len(curr_des) < 2 or len(train_des) < 2:
            return ()
        n_query = len(curr_des)
        if n_query * len(train_des) > 400_000_000:
            try:
                flann = cv2.FlannBasedMatcher({'algorithm': 1, 'trees': 4}, {'checks': 64}).knnMatch(curr_des, train_des, k=2)
                _reg._check_cancel(should_cancel)
                return flann
            except cv2.error:
                _reg._check_cancel(should_cancel)
                if aborted.is_set():
                    return ()
        if match_pool is None or n_query <= knn_chunk_rows:
            all_matches = []
            for start in range(0, n_query, knn_chunk_rows):
                _reg._check_cancel(should_cancel)
                all_matches.extend(_match_chunk(curr_des[start:start + knn_chunk_rows], start, train_des))
            _reg._check_cancel(should_cancel)
            return all_matches
        futures = []
        for start in range(0, n_query, knn_chunk_rows):
            if aborted.is_set():
                break
            _reg._check_cancel(should_cancel)
            futures.append(match_pool.submit(_match_chunk, curr_des[start:start + knn_chunk_rows], start, train_des))
        all_matches = []
        try:
            for fut in futures:
                _reg._check_cancel(should_cancel)
                while True:
                    try:
                        chunk = fut.result(timeout=0.05)
                        break
                    except _reg.concurrent.futures.TimeoutError:
                        _reg._check_cancel(should_cancel)
                all_matches.extend(chunk)
            _reg._check_cancel(should_cancel)
        except BaseException:
            aborted.set()
            for pending_fut in futures:
                pending_fut.cancel()
            raise
        return all_matches

    @contextmanager
    def _clamped_opencv_threads():
        if max_workers <= 1:
            yield
            return
        with _reg._warp_threads_lock:
            previous = cv2.getNumThreads()
            serial = 1 if _reg._active_backend_bounds_threads() else 0
            cv2.setNumThreads(serial)
            try:
                yield
            finally:
                cv2.setNumThreads(serial if previous == 1 else previous)

    def _reject_or_fallback(idx, last_index, reason, **extra):
        if failure_policy == 'fail':
            _reg._report_alignment(idx, 'homography', 'failed', reason=reason, reference_index=last_index, **extra)
            raise RejectedAlignmentFrame('Homography', idx, reason)
        _reg._report_alignment(idx, 'homography', 'fallback', reason=reason, reference_index=last_index,
                               transform=H_global, **extra)
        H_matrices.append(H_global.copy())

    feature_workers = _reg._cap_raw_workers(
        [_unrepaired(image) for image in images], max_workers, downscale_width, roi, is_luma=False)
    with _clamped_opencv_threads(), _reg._bounded_registration_map(
            get_features_task, images, feature_workers, should_cancel, stage='registration.features') as features:
        try:
            last_kps, last_des, last_scale, identity = next(features)
            source_identities = [identity]
            last_index = 0
            trajectory_failed = False

            for idx, (curr_kps, curr_des, curr_scale, identity) in enumerate(features, 1):
                source_identities.append(identity)
                _reg._check_cancel(should_cancel)
                if curr_des is None or len(curr_kps) < 4 or last_des is None:
                    logger.warning("Frame %d features insufficient. Keeping original position.", idx) if failure_policy != 'fail' else None
                    _reject_or_fallback(idx, last_index, 'insufficient features')
                    continue

                good_matches = [
                    m for pair in match_descriptors(curr_des, last_des)
                    if len(pair) == 2 and pair[0].distance < 0.70 * pair[1].distance
                    for m in (pair[0],)
                ]
                _reg._check_cancel(should_cancel)
                if len(good_matches) < 6:
                    logger.warning("Frame %d poor matches (%d). Keeping previous trajectory.", idx, len(good_matches)) if failure_policy != 'fail' else None
                    _reject_or_fallback(idx, last_index, 'insufficient matches', match_count=len(good_matches))
                    continue

                pts_curr = np.float32([curr_kps[m.queryIdx].pt for m in good_matches]).reshape(-1, 1, 2) / curr_scale
                pts_last = np.float32([last_kps[m.trainIdx].pt for m in good_matches]).reshape(-1, 1, 2) / last_scale
                H_local, mask = cv2.findHomography(pts_curr, pts_last, cv2.RANSAC, 5.0)
                _reg._check_cancel(should_cancel)
                from core._alignment_grid import validate_homography_inliers
                bound_reason = validate_homography_inliers(H_local, mask, pts_curr, pts_last, len(good_matches))
                if bound_reason is None:
                    if roi is not None:
                        H_local = _reg.conjugate_roi_matrix(H_local, roi[0], roi[1])
                    bound_reason = _reg.validate_transform_bounds(
                        H_local, (h_orig, w_orig), max_shift_x_ratio=max_shift_x_ratio,
                        max_shift_y_ratio=max_shift_y_ratio, max_rotation_deg=max_rotation_deg,
                        max_scale_change=max_scale_change, center=roi_center,
                    )
                if bound_reason is not None:
                    logger.warning("Frame %d alignment rejected (%s).", idx, bound_reason)
                    if failure_policy == 'fail':
                        _reg._report_alignment(idx, 'homography', 'failed', reason=bound_reason,
                                               reference_index=last_index, match_count=len(good_matches))
                        raise RejectedAlignmentFrame('Homography', idx, bound_reason)
                    _reg._report_alignment(idx, 'homography', 'fallback', reason=bound_reason,
                                           reference_index=last_index, transform=H_global, match_count=len(good_matches))
                    trajectory_failed = True
                    H_matrices.append(H_global.copy())
                else:
                    H_global = np.matmul(H_global, H_local)
                    H_matrices.append(H_global.copy())
                    details = {'match_count': len(good_matches)}
                    if mask is not None:
                        details['inlier_count'] = int(np.count_nonzero(mask))
                    if trajectory_failed:
                        details['reason'] = 'reference alignment fell back'
                    _reg._report_alignment(idx, 'homography', 'fallback' if trajectory_failed else 'aligned',
                                           reference_index=last_index, transform=H_global, **details)
                last_kps, last_des, last_scale, last_index = curr_kps, curr_des, curr_scale, idx
        except BaseException:
            aborted.set()
            raise
        finally:
            if match_pool is not None:
                match_pool.shutdown(wait=True, cancel_futures=True)
    del last_kps, last_des

    bounds, dsize, T_crop, do_crop = _reg._resolve_crop_geometry(H_matrices, (h_orig, w_orig), auto_crop)
    aligned_images, _, warp_device = _reg._warp_and_save_perspective(
        images, H_matrices, bounds, dsize, T_crop, do_crop, max_workers, should_cancel,
        defer_warps, 'homography', source_identities, plan_callback, interpolation,
        accelerate_warp, output_path, img_filenames,
    )
    if dispatch_callback is not None:
        dispatch_callback('homography', estimation='CPU', warp=warp_device)
    return aligned_images


@contextmanager
def _bounded_registration_map(function, values, workers, should_cancel=None, *,
                              stage=None, max_in_flight=None):
    """Consume ordered results with a bounded number of retained tasks."""
    from core import registration as _reg
    profile = _profile()
    _reg._check_cancel(should_cancel)
    pool = _reg.concurrent.futures.ThreadPoolExecutor(max_workers=workers)
    in_flight = workers if max_in_flight is None else max(workers, int(max_in_flight))
    pending = deque()
    source = iter(values)
    scratch = capture_scratch()
    ecc_gpu = _reg._deferred_ecc_gpu.get()

    def _raise_if_failed():
        for future in pending:
            if future.done() and future.exception() is not None:
                future.result()

    def submit_one():
        _reg._check_cancel(should_cancel)
        _raise_if_failed()
        try:
            value = next(source)
        except StopIteration:
            return
        _reg._check_cancel(should_cancel)
        _raise_if_failed()
        pending.append(pool.submit(run_with_scratch, scratch, run, value))

    def run(value):
        token = _reg._deferred_ecc_gpu.set(ecc_gpu) if ecc_gpu is not None else None
        try:
            _reg._check_cancel(should_cancel)
            if stage is not None and profile.enabled:
                with profile.stage(stage):
                    result = function(value)
            else:
                result = function(value)
            _reg._check_cancel(should_cancel)
            return result
        finally:
            if token is not None:
                _reg._deferred_ecc_gpu.reset(token)

    def consume():
        for _ in range(in_flight):
            submit_one()
        while pending:
            _reg._check_cancel(should_cancel)
            _raise_if_failed()
            future = pending[0]
            done, _ = _reg.concurrent.futures.wait((future,), timeout=0.05)
            if not done:
                continue
            result = future.result()
            del done, future
            pending.popleft()
            _reg._check_cancel(should_cancel)
            yield result
            del result
            submit_one()

    results = consume()
    try:
        yield results
    finally:
        results.close()
        for future in pending:
            future.cancel()
        pool.shutdown(wait=True, cancel_futures=True)
        pending.clear()
        close = getattr(source, 'close', None)
        if close is not None:
            close()


def _prepare_and_estimate_pairs(values, prepare, estimate, workers, should_cancel=None, *,
                                on_prepared=None, window=None, budget=None,
                                progress_callback=None):
    """Prepare each value and estimate each adjacent pair in one bounded pool."""
    from core import registration as _reg
    profile = _profile()
    _reg._check_cancel(should_cancel)
    count = len(values)
    if count < 2:
        raise ValueError('pair estimation needs at least two values')
    window = max(2, int(window if window is not None else workers + 1))
    prepare_bytes = budget.prepare_bytes if budget is not None else 0
    solve_bytes = budget.solve_bytes if budget is not None else 0
    task_bytes = budget.task_bytes if budget is not None else 0
    batch_prepares = prepare_bytes + solve_bytes > task_bytes
    prepare_until = min(window, count) if batch_prepares else count
    scratch = capture_scratch()

    def staged(stage, function, *args):
        held = list(args)

        def run():
            try:
                _reg._check_cancel(should_cancel)
                if profile.enabled:
                    with profile.stage(stage):
                        result = function(*held)
                else:
                    result = function(*held)
                _reg._check_cancel(should_cancel)
                return result
            finally:
                held.clear()

        return run

    from threadpoolctl import ThreadpoolController

    def init_worker():
        ThreadpoolController().select(user_api='openmp').limit(limits=1)

    with ThreadpoolController().select(user_api='openmp').limit(limits=1):
        pool = _reg.concurrent.futures.ThreadPoolExecutor(max_workers=workers, initializer=init_worker)
        prepared, ready, estimates, owned = {}, {}, {}, {}
        refs = [1 if idx in (0, count - 1) else 2 for idx in range(count)]
        identities, results = [None] * count, [None] * (count - 1)
        completed_estimates = next_prepare = 0
        next_estimate = 1
        from core._alignment_fingerprint import _close_device_item
        try:
            while next_estimate < count or estimates:
                _reg._check_cancel(should_cancel)
                for future in (*prepared.values(), *estimates.values()):
                    if future.done() and future.exception() is not None:
                        future.result()
                for index in [idx for idx, fut in estimates.items() if fut.done()]:
                    results[index - 1] = estimates.pop(index).result()
                    for fid in (index - 1, index):
                        refs[fid] -= 1
                        if refs[fid] <= 0:
                            _close_device_item(owned.pop(fid, None))
                    completed_estimates += 1
                    if progress_callback is not None:
                        progress_callback(completed_estimates, count - 1)
                        _reg._check_cancel(should_cancel)
                if batch_prepares and not estimates and next_estimate == prepare_until:
                    prepare_until = min(count, prepare_until + window - 1)
                work_left = task_bytes - solve_bytes * len(estimates)
                if prepare_bytes:
                    work_left -= prepare_bytes * sum(not fut.done() for fut in prepared.values())
                while (work_left >= solve_bytes and next_estimate < count
                       and (not batch_prepares or next_prepare == prepare_until)
                       and next_estimate in prepared and prepared[next_estimate - 1].done()
                       and prepared[next_estimate].done()):
                    prepared[next_estimate - 1].result()
                    prepared[next_estimate].result()
                    prepared.pop(next_estimate - 1)
                    previous, current = ready.pop(next_estimate - 1), ready[next_estimate]
                    owned[next_estimate - 1] = previous
                    owned[next_estimate] = current
                    estimates[next_estimate] = pool.submit(
                        run_with_scratch, scratch,
                        staged('registration.estimate', estimate, next_estimate, previous, current),
                    )
                    del previous, current
                    work_left -= solve_bytes
                    next_estimate += 1
                retained = set(prepared)
                for index in estimates:
                    retained.update((index - 1, index))
                while next_prepare < prepare_until and len(retained) < window and work_left >= prepare_bytes:
                    index = next_prepare

                    def prepare_one(index=index, value=values[index]):
                        result = prepare(value)
                        identities[index] = result[-1]
                        if on_prepared is not None:
                            on_prepared(index, result)
                        ready[index] = result

                    prepared[index] = pool.submit(
                        run_with_scratch, scratch,
                        staged('registration.prepare', _reg.carry_warp_accelerator(prepare_one)),
                    )
                    work_left -= prepare_bytes
                    retained.add(index)
                    next_prepare += 1
                if next_estimate >= count and not estimates:
                    break
                waiting = [fut for fut in (*prepared.values(), *estimates.values()) if not fut.done()]
                if waiting:
                    _reg.concurrent.futures.wait(waiting, timeout=0.05, return_when=_reg.concurrent.futures.FIRST_COMPLETED)
                waiting.clear()
        finally:
            for future in list(prepared.values()) + list(estimates.values()):
                future.cancel()
            pool.shutdown(wait=True, cancel_futures=True)
            for item in owned.values():
                _close_device_item(item)
            for item in ready.values():
                _close_device_item(item)
            prepared.clear()
            ready.clear()
            owned.clear()
            estimates.clear()
    _reg._check_cancel(should_cancel)
    return results, identities


def _save_registration(images, output_path, filenames, should_cancel):
    """Publish only after all transforms succeed; each file commits atomically."""
    from core import registration as _reg
    _reg._check_cancel(should_cancel)
    if not output_path:
        return
    import tempfile
    from core.source_frames import resolve_frame
    from utils.file_modes import apply_destination_mode
    from utils.image_utils import imwrite_auto

    os.makedirs(output_path, exist_ok=True)
    for index, image in enumerate(images):
        _reg._check_cancel(should_cancel)
        image = resolve_frame(image, should_cancel=should_cancel)
        _reg._check_cancel(should_cancel)
        name = filenames[index] if filenames else f'frame_{index:04d}.png'
        destination = os.path.join(output_path, name)
        fd, temporary = tempfile.mkstemp(prefix='.align-', suffix=os.path.splitext(name)[1], dir=output_path)
        os.close(fd)
        try:
            if not imwrite_auto(temporary, image):
                raise OSError(f"Could not save aligned frame: {name}")
            _reg._check_cancel(should_cancel)
            apply_destination_mode(temporary, destination)
            os.replace(temporary, destination)
        finally:
            if os.path.exists(temporary):
                os.unlink(temporary)
    _reg._check_cancel(should_cancel)


def _report_openfocus_transform(transform, reference_index):
    from core import registration as _reg
    if _reg.alignment_report.get() is None:
        return
    _reg._report_alignment(
        transform.source_index, 'openfocus',
        'reference' if transform.source_index == reference_index else
        'fallback' if transform.failure else 'aligned',
        transform=np.linalg.inv(transform.inverse_matrix),
        detector_parameters=list(transform.f8), pair_parameters=list(transform.pair_f8),
        reference_index=transform.reference_index, rounds=transform.rounds,
        **({'reason': transform.failure} if transform.failure else {}),
    )


def _align_openfocus_impl(input_source, output_path=None, img_filenames=None, *,
                          should_cancel=None, max_shift_ratio=.05, max_shift_x_ratio=None,
                          max_shift_y_ratio=None, failure_policy='continue',
                          reference_frame=1, rotation=0., magnification=3.,
                          alignment_roi=None, auto_crop=True, interpolation=None,
                          defer_warps=False, plan_callback=None, dispatch_callback=None, progress_callback=None):
    """Wide detector using the verified search and sampling behavior."""
    from dataclasses import replace
    from core import registration as _reg
    from core.frame_resolution_cache import ScopedCache, current, within_retention_limit
    from core.frame_storage import scratch_directory
    from core.openfocus_alignment import _alignment_spill_bytes, estimate_alignment_plan
    from core.source_frames import resolve_frame, scratch_source_headers, select_frame_scratch, without_source_cache_growth

    images = input_source
    if isinstance(input_source, str):
        paths = _reg._list_image_paths(input_source)
        images = [replace(f, shape=f.shape[:2]) if f.grayscale else f for f in scratch_source_headers(paths, should_cancel)]
        img_filenames = [os.path.basename(p) for p in paths]
    if images is None or not len(images):
        return []
    cache = current()
    large_stack = not within_retention_limit(images)
    cache_reads = cache.reuse_only() if large_stack and isinstance(cache, ScopedCache) else nullcontext()
    source_reads = without_source_cache_growth() if large_stack else nullcontext()
    with scratch_directory():
        height, width = images[0].shape[:2]
        select_frame_scratch(
            images, working_size=_alignment_spill_bytes(height, width, len(images), reference_frame),
            should_cancel=should_cancel,
        )
        try:
            with cache_reads, source_reads:
                plan = estimate_alignment_plan(
                    images, max_shift_ratio=max_shift_ratio, max_shift_x_ratio=max_shift_x_ratio,
                    max_shift_y_ratio=max_shift_y_ratio, reference_frame=reference_frame,
                    rotation=rotation, magnification=magnification, alignment_roi=alignment_roi,
                    auto_crop=auto_crop, interpolation=interpolation, should_cancel=should_cancel,
                    failure_policy=failure_policy, progress_callback=progress_callback,
                )
        except RejectedAlignmentFrame as error:
            for transform in error.completed_transforms:
                _report_openfocus_transform(transform, reference_frame - 1)
            _reg._report_alignment(error.frame_index, 'openfocus', 'failed', reason=error.reason)
            raise
        if plan_callback is not None:
            plan_callback(plan)
        result = _reg.apply_alignment_plan(images, plan, defer_warps=defer_warps, should_cancel=should_cancel)
        if output_path:
            _save_registration((resolve_frame(f, should_cancel=should_cancel) for f in result),
                               output_path, img_filenames, should_cancel)
        if dispatch_callback is not None and len(images) > 1:
            dispatch_callback('openfocus', estimation='CPU', warp='CPU')
        return result
