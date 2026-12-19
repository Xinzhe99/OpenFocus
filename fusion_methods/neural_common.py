"""Shared staging, cancellation and resource planning for neural fusion."""
from constants import RESOURCE_PREFERENCE_DEFAULT
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass, replace
from functools import partial
import os

import cv2
import numpy as np

from core.source_frames import ProcessedFrame, borrow_frame_region
from utils.performance_profile import current as _profile
from utils.sorting import natural_sort_key

ATTENTION_PAD_ALIGN = 64
_U16_TO_F32 = np.float32(255.0 / 65535.0)
_IMAGE_EXTS = ('.png', '.jpg', '.jpeg', '.jpe', '.jfif', '.webp', '.tif', '.tiff', '.bmp')

_STACKMFF_KERNELS = None
_STACKMFF_KERNELS_DISABLED = False


class StackMFFKernelUnavailable(MemoryError):
    """An optional specialization ran out of memory before touching its output."""


def clamp_threads(threads) -> int:
    return max(1, min(8, int(threads or 1)))


def cancel(should_cancel) -> None:
    if should_cancel is not None and should_cancel():
        from core.registration import RegistrationCancelled
        raise RegistrationCancelled()


def run_neural_ranges(workers: int, total: int, fn, *, parallel: bool = True):
    """Execute ``fn((start, stop))`` across partitioned ``[0, total)`` ranges."""
    if parallel and workers > 1 and total >= 2:
        from fusion_methods.neural_runtime import run_neural_tasks
        parts = min(workers, total)
        step = (total + parts - 1) // parts
        return run_neural_tasks(parts, [(i0, min(total, i0 + step)) for i0 in range(0, total, step)], fn)
    return [fn((0, total))]


@contextmanager
def neural_lease(execution_plan, should_cancel):
    if execution_plan is not None:
        yield
        return
    from core.resource_policy import heavy_job
    from fusion_methods.neural_runtime import inference_job
    with heavy_job(should_cancel), inference_job():
        yield


def read_stack(input_source, img_resize, should_cancel=None, execution_plan=None,
               *, preserve_grayscale=True):
    """Read source descriptors and defer each exact backend resize to its consumer."""
    from core.source_frames import process_frame, scan_source
    if isinstance(input_source, str):
        names = sorted((n for n in os.listdir(input_source) if n.lower().endswith(_IMAGE_EXTS)),
                       key=natural_sort_key)
        frames = []
        for name in names:
            cancel(should_cancel)
            frames.extend(scan_source(os.path.join(input_source, name), header_only=True,
                                      should_cancel=lambda: cancel(should_cancel)))
        if preserve_grayscale:
            frames = [process_frame(f, lambda image: image[:, :, 0], shape=f.shape[:2],
                                    should_cancel=should_cancel, scratch_bytes=0)
                      if f.grayscale else f for f in frames]
    else:
        frames = list(input_source)
    if not frames:
        raise ValueError("Empty image list")
    if img_resize:
        frames = [process_frame(
            f, lambda image: cv2.resize(image, img_resize),
            shape=(img_resize[1], img_resize[0]) + (f.shape[2:] if f.ndim != 3 or f.shape[2] != 1 else ()),
            should_cancel=should_cancel) for f in frames]
    if execution_plan is not None:
        from core.resource_policy import require_memory
        from core.source_frames import frame_resolution_bytes, source_cache_growth_bytes
        required = max(frame_resolution_bytes(f) for f in frames) + source_cache_growth_bytes(frames)
        if required:
            require_memory(required, user_limit=execution_plan.ram_budget)
    return frames


def is_bgr_rev_contiguous(image):
    """True when image is a contiguous C-order RGB buffer viewed via ::-1 as BGR."""
    return (isinstance(image, np.ndarray) and image.ndim == 3 and image.shape[2] == 3
            and image.strides[2] == -image.dtype.itemsize and image[:, :, ::-1].flags.c_contiguous)


def is_bgr_rev_strided(image):
    """True when image views an RGB buffer via ::-1 with positive row/col strides."""
    itemsize = getattr(getattr(image, 'dtype', None), 'itemsize', 0)
    return (isinstance(image, np.ndarray) and image.ndim == 3 and image.shape[2] == 3
            and itemsize > 0 and image.strides[0] > 0
            and image.strides[1] == 3 * itemsize and image.strides[2] == -itemsize)


def copy_tile_colors(pixels, normalize_stack, gain=1.0):
    """Pack one color tile in its backend's working domain."""
    from utils.image_utils import apply_exposure_gain

    if is_bgr_rev_strided(pixels) and pixels.dtype in (np.uint16, np.uint8):
        kernels = load_stackmff_kernels()
        if kernels is not None:
            rgb, (h, w) = pixels[:, :, ::-1], pixels.shape[:2]
            rgb_gain = isinstance(gain, tuple)
            scalar_gain = 1.0 if rgb_gain else gain
            try:
                if normalize_stack:
                    dst = np.empty((h, w, 3), dtype=np.float32)
                    pack_fn = (kernels.pack_rgb_u16_to_bgr_f32 if pixels.dtype == np.uint16
                               else kernels.pack_rgb_u8_to_bgr_f32)
                    pack_fn(rgb, 0, 0, h, w, dst, scalar_gain)
                    if rgb_gain:
                        apply_exposure_gain(dst, gain, copy=False)
                    return dst
                if pixels.dtype == np.uint8 and gain == 1.0:
                    dst = np.empty((h, w, 3), dtype=np.uint8)
                    kernels.pack_rgb_u8_to_bgr_u8(rgb, 0, 0, h, w, dst)
                    return dst
            except StackMFFKernelUnavailable:
                pass
    crop = np.array(pixels, dtype=np.float32 if normalize_stack else pixels.dtype, copy=True, order='C')
    if pixels.dtype == np.uint16:
        crop *= _U16_TO_F32
    return apply_exposure_gain(crop, gain, copy=False)


@dataclass(frozen=True, eq=False, kw_only=True)
class _TileCrop(ProcessedFrame):
    """Pack a single admitted crop on demand without caching its pixels."""

    region: tuple

    def full_resolution(self, *, should_cancel=None, cache_result=True, store_result=True):
        def cancelled():
            return ((should_cancel is not None and should_cancel()) or
                    (self.should_cancel is not None and self.should_cancel()))

        cancel(cancelled)
        with _profile().stage('resolve_region'):
            with borrow_frame_region(self.source, self.region, should_cancel=cancelled) as pixels:
                if pixels.shape != self.shape:
                    raise ValueError('All frames must have the same dimensions')
                crop = self.processor(pixels)
        cancel(cancelled)
        return crop


def tile_sources(frames, coords, *, exposure_gains=None, should_cancel=None):
    """Describe packed crops in the same working domain as eager tile staging."""
    x0, y0, x1, y1 = coords
    region = np.s_[y0:y1, x0:x1]
    normalize_stack = any(frame.dtype == np.uint16 for frame in frames)
    expected_hw = (y1 - y0, x1 - x0)
    sources = []
    for index, frame in enumerate(frames):
        cancel(should_cancel)
        if frame.shape[0] < y1 or frame.shape[1] < x1:
            raise ValueError('All frames must have the same dimensions')
        gain = exposure_gains[index] if exposure_gains is not None else 1.0
        shape = expected_hw + frame.shape[2:]
        if (isinstance(frame, np.ndarray) and not normalize_stack and gain == 1.0
                and frame.dtype in (np.uint8, np.float32)):
            view = frame[y0:y1, x0:x1]
            if view.shape[:2] != expected_hw:
                raise ValueError('All frames must have the same dimensions')
            sources.append(view)
            continue
        converted = normalize_stack or (gain != 1.0 and frame.dtype != np.uint8)
        dtype = np.dtype(np.float32) if converted else frame.dtype
        pack = partial(copy_tile_colors, normalize_stack=normalize_stack, gain=gain)
        sources.append(_TileCrop(frame, pack, shape, dtype, should_cancel, region=region))
    return sources


def working_frame(frame, normalize_stack):
    """Convert a single frame exactly as 16-bit stack normalization does."""
    from core.source_frames import resolve_frame
    frame = resolve_frame(frame)
    if not normalize_stack or frame.dtype == np.float32:
        return frame
    result = frame.astype(np.float32)
    if frame.dtype == np.uint16:
        result *= _U16_TO_F32
    return result


def write_luma_plane(frame, destination):
    """Write BT.601 luma at 0-1 into one float32 model input plane."""
    if frame.ndim == 2:
        gray = frame
    elif frame.shape[2] == 1:
        gray = frame[:, :, 0]
    elif frame.dtype == np.float32:
        cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY, dst=destination)
        gray = destination
    else:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    scale = np.float32(65535 if gray.dtype == np.uint16 else 255)
    np.divide(gray, scale, out=destination, dtype=np.float32)


def _pad_width(arr, h, w, pw, pad_mode):
    if pw:
        if pad_mode == 'reflect' and pw < w:
            arr[:h, w:] = arr[:h, w - 2::-1][:, :pw]
        else:
            arr[:h, w:] = arr[:h, w - 1:w]


def _pad_plane_2d(dst_plane, h, w, ph, pw, pad_mode):
    """Pad dst_plane[0:h, 0:w] in-place out to (h + ph, w + pw)."""
    _pad_width(dst_plane, h, w, pw, pad_mode)
    if ph:
        if pad_mode == 'reflect' and ph < h:
            dst_plane[h:, :] = dst_plane[h - 2::-1, :][:ph, :]
        else:
            dst_plane[h:, :] = dst_plane[h - 1:h, :]


def _run_3ch_luma_bands(h, w, pw, band_rows, pad_mode, workers, use_band_threads,
                         should_cancel, dst_plane, scratch, buf_dtype, alloc_always, fill_band):
    wp = w + pw
    inv255 = np.float32(255.0)
    need_buf = alloc_always or bool(pw)

    def _band(rng):
        s_arr = (scratch[:band_rows, :wp]
                 if (rng[0] == 0 and need_buf and scratch is not None and buf_dtype == np.float32
                     and scratch.shape[0] >= band_rows and scratch.shape[1] == wp)
                 else (np.empty((band_rows, wp, 3), dtype=buf_dtype) if need_buf else None))
        for y0 in range(rng[0], rng[1], band_rows):
            cancel(should_cancel)
            y1 = min(rng[1], y0 + band_rows)
            bh = y1 - y0
            src_band = fill_band(y0, y1, bh, s_arr)
            if pw:
                _pad_width(src_band, bh, w, pw, pad_mode)
            dst_slice = dst_plane[y0:y1, :wp]
            if src_band.dtype == np.float32:
                cv2.cvtColor(src_band, cv2.COLOR_BGR2GRAY, dst=dst_slice)
                np.divide(dst_slice, inv255, out=dst_slice, dtype=np.float32)
            else:
                np.divide(cv2.cvtColor(src_band, cv2.COLOR_BGR2GRAY), inv255,
                          out=dst_slice, dtype=np.float32)

    run_neural_ranges(workers, h, _band, parallel=use_band_threads)


def write_luma_plane_fast(raw, dst_plane, normalize_stack, *, ph=0, pw=0,
                          pad_mode='edge', threads=1, should_cancel=None,
                          kernels=None, scratch=None):
    """Write BT.601 normalized [0-1] luma + padding bit-exact with reference."""
    h, w = raw.shape[:2]
    wp = w + pw
    if dst_plane.shape != (h + ph, wp):
        raise ValueError('All frames must have the same dimensions')
    workers = clamp_threads(threads)
    inv255 = np.float32(255.0)
    use_band_threads = workers > 1 and h * w >= 262144 and h >= 2

    if raw.ndim == 2 or (raw.ndim == 3 and raw.shape[2] == 1):
        gray = raw if raw.ndim == 2 else raw[:, :, 0]
        if normalize_stack and gray.dtype == np.uint16:
            band_rows = min(h, max(1, (256 * 1024) // max(1, w * 4)))

            def _gray_u16_band(rng):
                buf_arr = (scratch[:band_rows, :w, 0]
                           if (rng[0] == 0 and scratch is not None
                               and scratch.shape[0] >= band_rows and scratch.shape[1] >= w)
                           else np.empty((band_rows, w), dtype=np.float32))
                for y0 in range(rng[0], rng[1], band_rows):
                    cancel(should_cancel)
                    y1 = min(rng[1], y0 + band_rows)
                    buf = buf_arr[:y1 - y0]
                    np.multiply(gray[y0:y1], _U16_TO_F32, out=buf, dtype=np.float32)
                    np.divide(buf, inv255, out=dst_plane[y0:y1, :w], dtype=np.float32)

            run_neural_ranges(workers, h, _gray_u16_band, parallel=use_band_threads)
        else:
            scale = np.float32(65535 if gray.dtype == np.uint16 else 255)
            np.divide(gray, scale, out=dst_plane[:h, :w], dtype=np.float32)
        _pad_plane_2d(dst_plane, h, w, ph, pw, pad_mode)
        return

    if raw.ndim == 3 and raw.shape[2] == 3:
        is_c = raw.flags.c_contiguous
        is_rev = False if is_c else is_bgr_rev_contiguous(raw)
        if raw.dtype == np.float32 and is_c and not pw and not use_band_threads:
            cv2.cvtColor(raw, cv2.COLOR_BGR2GRAY, dst=dst_plane[:h, :w])
            np.divide(dst_plane[:h, :w], inv255, out=dst_plane[:h, :w], dtype=np.float32)
            _pad_plane_2d(dst_plane, h, wp, ph, 0, pad_mode)
            return

        if raw.dtype == np.uint8 and not normalize_stack and (is_c or is_rev):
            kernels = kernels if kernels is not None else load_stackmff_kernels()
            if kernels is not None:
                kfn = kernels.bgr_u8_to_luma_rows if is_c else kernels.rgb_u8_to_luma_rows
                src = raw if is_c else raw[:, :, ::-1]
                try:
                    run_neural_ranges(workers, h, lambda rng: kfn(src, dst_plane, rng[0], rng[1]),
                                      parallel=use_band_threads)
                except StackMFFKernelUnavailable:
                    pass
                else:
                    _pad_plane_2d(dst_plane, h, w, ph, pw, pad_mode)
                    return

        if raw.dtype == np.float32 and is_c:
            band_rows = min(h, max(1 if pw else 64, (256 * 1024) // max(1, (wp * 12) if pw else (w * 4))))

            def _fill_f32(y0, y1, bh, s_arr):
                if not pw:
                    return raw[y0:y1]
                s_view = s_arr[:bh]
                s_view[:, :w] = raw[y0:y1]
                return s_view

            _run_3ch_luma_bands(h, w, pw, band_rows, pad_mode, workers, use_band_threads,
                                 should_cancel, dst_plane, scratch, np.float32, False, _fill_f32)
            _pad_plane_2d(dst_plane, h, wp, ph, 0, pad_mode)
            return

        if (raw.dtype == np.uint16 or (raw.dtype == np.uint8 and normalize_stack)) and (is_c or is_rev):
            kernels = kernels if kernels is not None else load_stackmff_kernels()
            if kernels is not None:
                pack_pair = ((kernels.pack_bgr_u16_to_bgr_f32_rows, kernels.pack_bgr_u8_to_bgr_f32_rows)
                             if is_c else (kernels.pack_rgb_u16_to_bgr_f32_rows, kernels.pack_rgb_u8_to_bgr_f32_rows))
                pack_fn = pack_pair[0 if raw.dtype == np.uint16 else 1]
                src = raw if is_c else raw[:, :, ::-1]
                band_rows = min(h, max(1, (256 * 1024) // max(1, wp * 12)))

                def _fill_pack(y0, y1, bh, s_arr):
                    pack_fn(src, y0, y1, s_arr)
                    return s_arr[:bh]

                try:
                    _run_3ch_luma_bands(h, w, pw, band_rows, pad_mode, workers, use_band_threads,
                                         should_cancel, dst_plane, scratch, np.float32, True, _fill_pack)
                except StackMFFKernelUnavailable:
                    pass
                else:
                    _pad_plane_2d(dst_plane, h, wp, ph, 0, pad_mode)
                    return

        if (not is_c and not is_rev and not normalize_stack and raw.dtype in (np.uint8, np.float32)
                and raw.strides[0] > 0 and raw.strides[1] == 3 * raw.dtype.itemsize
                and raw.strides[2] == raw.dtype.itemsize):
            band_rows = min(h, max(1, (256 * 1024) // max(1, wp * 4)))

            def _fill_strided(y0, y1, bh, s_arr):
                band = np.ascontiguousarray(raw[y0:y1])
                if not pw:
                    return band
                s_view = s_arr[:bh]
                s_view[:, :w] = band
                return s_view

            _run_3ch_luma_bands(h, w, pw, band_rows, pad_mode, workers, use_band_threads,
                                 should_cancel, dst_plane, None, raw.dtype, False, _fill_strided)
            _pad_plane_2d(dst_plane, h, wp, ph, 0, pad_mode)
            return

        if not (ph or pw) and (normalize_stack or raw.dtype in (np.uint8, np.float32)):
            needs_buffer = normalize_stack and raw.dtype != np.float32
            band_rows = min(h, max(1, (256 * 1024) // max(1, w * 12)))

            def _fill_unpadded(y0, y1, bh, s_arr):
                band = raw[y0:y1]
                if not needs_buffer:
                    return band
                buf = s_arr[:bh]
                if raw.dtype == np.uint16:
                    np.multiply(band, _U16_TO_F32, out=buf, dtype=np.float32)
                else:
                    buf[:] = band
                return buf

            _run_3ch_luma_bands(h, w, 0, band_rows, pad_mode, workers, use_band_threads,
                                 should_cancel, dst_plane, scratch, np.float32, needs_buffer,
                                 _fill_unpadded)
            return

    work = working_frame(raw, normalize_stack)
    if ph or pw:
        work = np.pad(work, ((0, ph), (0, pw)) + ((0, 0),) * (work.ndim - 2), mode=pad_mode)
    write_luma_plane(work, dst_plane)


def stage_planes(frames, align, should_cancel=None, *, threads=1, pad_luma=False):
    """Stage a padded image grid as float32 luma at 0-1."""
    from core.source_frames import resolve_frame

    h, w = frames[0].shape[:2]
    hp, wp = h + (-h) % align, w + (-w) % align
    ph, pw = hp - h, wp - w
    mode = 'reflect' if ph < h and pw < w else 'edge'
    batch = np.empty((1, len(frames), hp, wp), dtype=np.float32)
    normalize_stack = any(frame.dtype == np.uint16 for frame in frames)
    workers = clamp_threads(threads)
    kernels = load_stackmff_kernels()
    # V3/V4 convert at the logical width: padding BGR first can move pixels
    # from OpenCV's scalar tail into its SIMD loop and change float rounding.
    stage_ph, stage_pw = (0, 0) if pad_luma else (ph, pw)
    stage_w = w + stage_pw
    need_scratch = bool(stage_pw) or (normalize_stack and (kernels is not None or pad_luma))
    band_rows = min(h, max(1, (256 * 1024) // max(1, stage_w * 12)))

    def _stage_frame(raw, dst, threads, scratch):
        write_luma_plane_fast(
            raw, dst[:h + stage_ph, :stage_w], normalize_stack,
            ph=stage_ph, pw=stage_pw, pad_mode=mode, threads=threads,
            should_cancel=should_cancel, kernels=kernels, scratch=scratch)
        if pad_luma:
            _pad_plane_2d(dst, h, w, ph, pw, mode)

    layer_workers = min(workers, max(1, (len(frames) * h * w) // 4194304)) if h * w >= 32768 else 1
    if layer_workers > 1 and len(frames) >= 4 and all(isinstance(f, np.ndarray) for f in frames):
        def _stage_range(rng):
            scratch = np.empty((band_rows, stage_w, 3), dtype=np.float32) if need_scratch else None
            for idx in range(rng[0], rng[1]):
                cancel(should_cancel)
                _stage_frame(frames[idx], batch[0, idx], 1, scratch)

        run_neural_ranges(layer_workers, len(frames), _stage_range)
    else:
        scratch = np.empty((band_rows, stage_w, 3), dtype=np.float32) if need_scratch else None
        for index, frame in enumerate(frames):
            cancel(should_cancel)
            raw = resolve_frame(frame, should_cancel=should_cancel)
            _stage_frame(raw, batch[0, index], workers, scratch)
            del raw
    cancel(should_cancel)
    return batch


def normalized_frames(frames, should_cancel=None):
    """Describe normalization without retaining processed full colour sources."""
    from core.source_frames import normalize_frames
    cancel(should_cancel)
    return normalize_frames(frames, should_cancel)


def attention_inference_bytes(frames, height, width, channels, device, result_count=1,
                              *, linear_layers=False, itemsize=4):
    """Host working set and new VRAM requirement for a whole inference."""
    from fusion_methods.neural_runtime import (
        UNIFIED_MEMORY_KINDS, VRAM_GATED_KINDS, estimate_inference_bytes,
        estimate_linear_device_bytes, native_startup_bytes,
    )
    hp = height + (-height) % ATTENTION_PAD_ALIGN
    wp = width + (-width) % ATTENTION_PAD_ALIGN
    inference = estimate_inference_bytes(frames, height, width, device, linear_layers=linear_layers)
    if linear_layers and device == 'TORCH_CUDA':
        host = (frames * hp * wp * max(4, channels * max(1, int(itemsize)))
                + height * width * (channels + 1) * 4
                + result_count * height * width * channels * 4 + native_startup_bytes(device))
    else:
        host = (frames * hp * wp * 4 * (2 * channels + 3)
                + result_count * height * width * channels * 4 + inference)
        if device in UNIFIED_MEMORY_KINDS:
            host += native_startup_bytes(device)
    vram = 0
    if device in VRAM_GATED_KINDS:
        vram = (estimate_linear_device_bytes(frames, height, width, device) if linear_layers
                else inference + frames * hp * wp * 24)
    return host, vram


def plan_attention_inference(algorithm, frames, model_path, device, thread_count=None,
                             resource_preference=RESOURCE_PREFERENCE_DEFAULT, execution_plan=None,
                             result_count=1, fixed_bytes=0, height=None, width=None):
    """Admit the compact runtime's working set before creating a session."""
    from core.resource_policy import ResourceLimitError, Workload, plan_execution, probe_resources
    from core.source_frames import frame_resolution_bytes, source_cache_growth_bytes
    from fusion_methods.neural_runtime import apply_inference_budget, candidate_devices

    preferred = device
    if execution_plan is not None:
        if device != 'CPU':
            device = getattr(execution_plan, 'device_kind', device)
        thread_count = min(thread_count or execution_plan.native_threads, execution_plan.native_threads)
    h, w = frames[0].shape[:2]
    h = int(height) if height is not None else h
    w = int(width) if width is not None else w
    n, c = len(frames), (frames[0].shape[2] if frames[0].ndim == 3 else 1)
    fixed_bytes += max(frame_resolution_bytes(f) for f in frames) + source_cache_growth_bytes(frames)
    itemsize = max(frame.dtype.itemsize for frame in frames)
    snapshot = probe_resources()
    requested = device
    linear_layers = (algorithm == 'stackmffv4')
    eff_itemsize = 4 if len({np.dtype(f.dtype) for f in frames}) > 1 else itemsize
    for device in candidate_devices(requested):
        host, _ = attention_inference_bytes(n, h, w, c, device, result_count,
                                            linear_layers=linear_layers, itemsize=eff_itemsize)
        required_ram = host + fixed_bytes
        workload = Workload(algorithm=algorithm, frames=n, height=h, width=w, channels=c,
                            itemsize=itemsize, parallel_layer='native',
                            fixed_bytes=required_ram, per_worker_bytes=0)
        try:
            plan = plan_execution(workload, snapshot, preference=resource_preference,
                                  user_threads=thread_count,
                                  ram_budget_override=execution_plan.ram_budget if execution_plan else None)
        except ResourceLimitError:
            if device == 'CPU':
                raise
            continue
        fallback = getattr(execution_plan, 'device_fallback', None)
        if preferred != 'CPU' and requested == 'CPU' and not fallback:
            fallback = 'execution plan selected CPU'
        if device != requested:
            fallback = f'{requested} did not fit the host memory budget'
        plan = replace(plan, device_kind=device, device_fallback=fallback, required_ram=required_ram,
                       vram_budget=getattr(execution_plan, 'vram_budget', 0))
        apply_inference_budget(plan)
        return model_path, device, plan


def plan_rgb_staging(plan, tile_count, tile_bytes, scratch_bytes, byte_cap):
    """Admit extra RGB tile data alongside the full inference working set."""
    limit = min(tile_count, min(byte_cap, plan.ram_budget // 4) // tile_bytes)
    reserved = plan.required_ram + scratch_bytes
    if limit < 2 or reserved + tile_bytes > plan.ram_budget:
        return None, 1
    kernels = load_stackmff_kernels()
    if kernels is None:
        return None, 1
    from core.resource_policy import probe_memory, ram_ceiling
    headroom = min(plan.ram_budget, ram_ceiling(probe_memory()))
    size = min(limit, 1 + (headroom - reserved) // tile_bytes)
    return (kernels, size) if size > 1 else (None, 1)


def disable_stackmff_kernels():
    global _STACKMFF_KERNELS_DISABLED
    _STACKMFF_KERNELS_DISABLED = True


def reset_stackmff_kernels():
    global _STACKMFF_KERNELS_DISABLED
    _STACKMFF_KERNELS_DISABLED = False


def load_stackmff_kernels():
    """Load the optional native dispatchers for this inference job."""
    global _STACKMFF_KERNELS
    if _STACKMFF_KERNELS_DISABLED:
        return None
    if _STACKMFF_KERNELS is not None:
        return _STACKMFF_KERNELS
    from core.algorithm_adapters import DEPTH_KERNEL_STARTUP_BYTES
    from core.resource_policy import probe_memory, require_memory
    try:
        require_memory(DEPTH_KERNEL_STARTUP_BYTES, probe_memory())
        from fusion_methods import _stackmff_kernels
    except MemoryError:
        disable_stackmff_kernels()
        return None
    except ImportError:
        return None
    _STACKMFF_KERNELS = _stackmff_kernels
    return _STACKMFF_KERNELS


def _ycbcr_to_bgr(luma, cb, cr):
    luma = luma.astype(np.float32, copy=False)
    cb, cr = cb - 128.0, cr - 128.0
    return np.stack((luma + 1.773 * cb, luma - 0.714 * cr - 0.344 * cb, luma + 1.403 * cr), axis=-1)


def _select_v1_nearest_kernel(kernels, raw, target_shape):
    """Return (kernel_rows_fn, src_array) for a single frame, or (None, None)."""
    if kernels is None or raw.ndim != 3 or raw.shape[2] < 3 or raw.shape[:2] != target_shape:
        return None, None
    if raw.flags.c_contiguous:
        fn = {np.float32: kernels.v1_update_nearest_f32_rows,
              np.uint16: kernels.v1_update_nearest_u16_rows,
              np.uint8: kernels.v1_update_nearest_u8_rows}.get(raw.dtype.type)
        return (fn, raw) if fn is not None else (None, None)
    if is_bgr_rev_contiguous(raw) and raw.shape[2] == 3:
        fn = {np.uint16: kernels.v1_update_nearest_rgb_u16_rows,
              np.uint8: kernels.v1_update_nearest_rgb_u8_rows}.get(raw.dtype.type)
        return (fn, raw[:, :, ::-1]) if fn is not None else (None, None)
    return None, None


def tensor_to_bgr(fused_luma, frames, should_cancel=None, *, threads=1):
    """Colour reconstruction from the frame whose luma matches the prediction."""
    from core.source_frames import resolve_frame

    cancel(should_cancel)
    normalize_stack = any(frame.dtype == np.uint16 for frame in frames)
    target = np.clip(fused_luma, 0.0, 255.0).astype(np.float32, copy=False)
    best = np.empty(target.shape, dtype=np.float32)
    cb, cr = np.empty_like(best), np.empty_like(best)
    kernels = load_stackmff_kernels()
    workers = clamp_threads(threads)
    h, w = target.shape
    luma = work = better = None
    target_c = np.ascontiguousarray(target) if kernels is not None else None
    resident_pairs = None
    row_workers = min(workers, h, max(1, (h * w) // 16384))
    if (row_workers > 1 and kernels is not None and h >= 2 and h * w >= 65536
            and all(isinstance(frame, np.ndarray) for frame in frames)):
        pairs = [_select_v1_nearest_kernel(kernels, frame, (h, w)) for frame in frames]
        if all(pair[0] is not None for pair in pairs):
            resident_pairs = pairs

    if resident_pairs is not None:
        def _nearest_band(rng):
            for idx, (kfn, src) in enumerate(resident_pairs):
                cancel(should_cancel)
                kfn(src, target_c, best, cb, cr, idx == 0, rng[0], rng[1])

        try:
            run_neural_ranges(row_workers, h, _nearest_band)
        except StackMFFKernelUnavailable:
            kernels = target_c = resident_pairs = None

    if resident_pairs is None:
        for index, frame in enumerate(frames):
            cancel(should_cancel)
            raw = resolve_frame(frame, should_cancel=should_cancel)
            used_kernel = False
            kfn, src = _select_v1_nearest_kernel(kernels, raw, (h, w))
            if kfn is not None:
                try:
                    run_neural_ranges(
                        workers, h,
                        lambda rng, _fn=kfn, _src=src, _first=(index == 0): _fn(
                            _src, target_c, best, cb, cr, _first, rng[0], rng[1]),
                        parallel=workers > 1 and h * w >= 262144 and h >= 2)
                except StackMFFKernelUnavailable:
                    kernels = target_c = None
                else:
                    used_kernel = True
            if not used_kernel:
                if luma is None:
                    luma, work = np.empty_like(best), np.empty_like(best)
                    better = np.empty(best.shape, dtype=bool)
                source = working_frame(raw, normalize_stack).astype(np.float32, copy=False)
                if source.ndim == 3 and source.shape[2] == 1:
                    source = source[:, :, 0]
                blue, green, red = ((source,) * 3 if source.ndim == 2
                                    else (source[:, :, 0], source[:, :, 1], source[:, :, 2]))
                np.multiply(red, np.float32(0.299), out=luma)
                np.multiply(green, np.float32(0.587), out=work)
                np.add(luma, work, out=luma)
                np.multiply(blue, np.float32(0.114), out=work)
                np.add(luma, work, out=luma)
                np.subtract(luma, target, out=work)
                np.abs(work, out=work)
                if index == 0:
                    better.fill(True)
                else:
                    np.less(work, best, out=better)
                    better |= np.isnan(work) & ~np.isnan(best)
                np.copyto(best, work, where=better)
                np.subtract(blue, luma, out=cb, where=better)
                np.subtract(red, luma, out=cr, where=better)
                del source, blue, green, red
            del kfn, src, raw

    cancel(should_cancel)
    if kernels is not None and target_c is not None:
        result = np.empty((h, w, 3), dtype=np.float32)

        def convert_rows(rows):
            try:
                kernels.v1_ycbcr_to_bgr_rows(target_c, cb, cr, result, *rows)
            except StackMFFKernelUnavailable:
                return False
            return True

        parts = row_workers if resident_pairs is not None else min(workers, h)
        if all(run_neural_ranges(parts, h, convert_rows, parallel=parts > 1 and h * w >= 65536)):
            return result
        del result
    cb *= np.float32(0.564)
    cb += np.float32(128)
    cr *= np.float32(0.713)
    cr += np.float32(128)
    result = _ycbcr_to_bgr(target, cb, cr)
    return np.clip(result, 0.0, 255.0, out=result)


def finalize_fused_output(fused, frames, *, grayscale=False):
    """Clip and cast a 0-255 fused array to the stack's output dtype."""
    from utils.image_utils import fuse_output_dtype
    if not any(frame.dtype == np.uint16 for frame in frames) and fuse_output_dtype(frames) is np.uint8:
        fused = np.clip(np.round(fused), 0, 255).astype(np.uint8)
    else:
        np.clip(fused, 0.0, 255.0, out=fused)
    return fused[..., 0] if grayscale else fused


def run_whole_stack_fusion(input_source, img_resize, progress_callback, should_cancel,
                           execution_plan, tile_plan, fuse_fn, *,
                           preserve_grayscale=True, heavy_only=False):
    """Common whole-stack fusion wrapper handling leases, stack reading, and progress."""
    from core.resource_policy import heavy_job
    lease = (heavy_job(should_cancel) if (execution_plan is None and tile_plan is None) else nullcontext()
             if heavy_only else neural_lease(tile_plan or execution_plan, should_cancel))
    with lease:
        cancel(should_cancel)
        frames = read_stack(input_source, img_resize, should_cancel, execution_plan,
                            preserve_grayscale=preserve_grayscale)
        if len(frames) < 2:
            raise ValueError("At least two images are required for fusion")
        if progress_callback is not None:
            progress_callback(0, 1)
        result = fuse_fn(frames)
        cancel(should_cancel)
        if progress_callback is not None:
            progress_callback(1, 1)
        cancel(should_cancel)
        return result


def attention_batch_fuse(tiles_list, model_path, use_gpu, mode, should_cancel,
                         thread_count, resource_preference, execution_plan,
                         focus_callback, tile_plan, validate_fn, normalize_fn,
                         prepare_fn, stage_fn, probs_fn, blend_fn, direct_fn=None):
    """Shared tile-batch execution loop for StackMFF V3 and V4."""
    with neural_lease(tile_plan or execution_plan, should_cancel):
        cancel(should_cancel)
        if not tiles_list:
            return []
        validate_fn(tiles_list)
        mode = normalize_fn(mode)
        profile = _profile()
        if tile_plan is None:
            with profile.stage('plan_attention_inference'):
                model, device, plan = prepare_fn(
                    tiles_list[0], model_path, use_gpu, thread_count,
                    resource_preference, execution_plan, len(tiles_list))
            if profile.enabled:
                profile.add('threads', 'plan_attention_inference', plan.native_threads)
        else:
            model, device, plan = model_path, tile_plan.device_kind, tile_plan
        results = []
        for frames in tiles_list:
            cancel(should_cancel)
            h, w = frames[0].shape[:2]
            grayscale = frames[0].ndim == 2
            fused = direct_fn(frames, model, device, mode, plan, profile) if direct_fn is not None else None
            if fused is None:
                with profile.stage('stage_gray'):
                    batch_input = stage_fn(frames, should_cancel, threads=plan.native_threads)
                with profile.stage('probabilities'):
                    probs = probs_fn(batch_input, model, device, mode, should_cancel, plan.native_threads)
                del batch_input
                with profile.stage('blend_tile'):
                    fused = blend_fn(probs[0, :, :h, :w], frames, mode, should_cancel,
                                     focus_callback, threads=plan.native_threads)
                del probs
            results.append(finalize_fused_output(fused, frames, grayscale=grayscale))
        cancel(should_cancel)
        return results


def model_probabilities_common(frames, model_path, use_gpu, sigma, should_cancel,
                               thread_count, resource_preference, execution_plan,
                               validate_fn, prepare_fn, stage_fn, forward_fn):
    """Shared per-pixel [N, H, W] probability inference for StackMFF V3 and V4."""
    with neural_lease(execution_plan, should_cancel):
        cancel(should_cancel)
        validate_fn([frames])
        model, device, plan = prepare_fn(frames, model_path, use_gpu, thread_count,
                                         resource_preference, execution_plan)
        batch = stage_fn(frames, should_cancel, threads=plan.native_threads)
        probs = forward_fn(batch, model, device, sigma, should_cancel, plan.native_threads)
        h, w = frames[0].shape[:2]
        result = probs[0, :, :h, :w]
        cancel(should_cancel)
        return result
