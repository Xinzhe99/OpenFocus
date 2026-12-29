"""Bounded OpenCL depth activity and ordered merge for OpenFocus B."""
from dataclasses import replace

import numpy as np

from core.frame_storage import async_upload_view
from fusion_methods import _frame_prefetch
from fusion_methods import _openfocus_gpu_base as _base
from fusion_methods._openfocus_gpu_base import (
    _CL_REFLECT_PRELUDE,
    _PREVIEW_KERNEL,
    _WORKSPACE_RESERVE_BYTES,
    GpuError,
    _PinnedUploader,
    _PreviewPlaneReader,
    _SlotRing,
    _build_cached_program,
    _build_filter_program,
    _cache_lock,
    _check_float_frame,
    _device_cache_key,
    _device_lock,
    _drain_command_queue,
    _enqueue_kernel,
    _event_wait_list,
    _get_shared_context,
    _get_transfer_queue,
    _gf_frame_upload_bytes,
    _gf_source_staging_bytes,
    _invalidate_shared_context,
    _is_weak_integrated_gpu as _is_weak_integrated_gpu,
    _prepare_gpu_upload,
    _prepare_resized_f32,
    _release_buffers,
    _transfer_queue_lock,
    _upload_kind,
    _validate_and_normalize_dtype,
    _wait_event,
    device_status as device_status,
    gpu_available as gpu_available,
    log_fallback as log_fallback,
    opencl_device_name,
    probe_device_name as probe_device_name,
)
from utils.logging_setup import get_logger

_LOG = get_logger(__name__)
_SHARED_CONTEXT = _base._SHARED_CONTEXT
_PROGRAM_CACHE = _DEPTH_PROGRAM_CACHE = None
_TRANSFER_QUEUE_CACHE = _base._TRANSFER_QUEUE_CACHE
_nvml_state = _base._nvml_state
_nvml_atexit_registered = _base._nvml_atexit_registered

_device = _base._device_impl
_fp32_build_options = _base._fp32_build_options_impl
_free_vram = _base._free_vram_impl
_nvml_free_vram = _base._nvml_free_vram_impl
_dxgi_free_vram = _base._dxgi_free_vram_impl
_linux_drm_free_vram = _base._linux_drm_free_vram_impl
_opencl_dxgi_identity = _base._opencl_dxgi_identity_impl
_opencl_pci_address = _base._opencl_pci_address_impl

_MERGE_KERNEL_NAMES = (
    'activity', 'merge', 'merge_u8_i64', 'merge_u16_u16', 'merge_u8_u16',
    'merge_bgr_rev', 'merge_u8_i64_bgr_rev', 'merge_u16_u16_bgr_rev', 'merge_u8_u16_bgr_rev',
    'merge_band', 'merge_u8_i64_band', 'merge_u16_u16_band', 'merge_u8_u16_band',
    'merge_bgr_rev_band', 'merge_u8_i64_bgr_rev_band', 'merge_u16_u16_bgr_rev_band', 'merge_u8_u16_bgr_rev_band',
    'merge_out_u8', 'merge_acc_to_f32', 'preview_sample',
)
_DEPTH_KERNEL_NAMES = (
    'gray_u8', 'gray_u16', 'detail_pool', 'detail_smooth', 'detail_smooth_h',
    'detail_smooth_v', 'detail_select', 'init_detail', 'detail_confidence',
    'confidence', 'zero_u32', 'confidence_hist', 'apply_detail',
    'activity', 'init_activity', 'select_activity', 'guide', 'snap', 'sample_focus_plane',
)
_FILTER_KERNEL_NAMES = ('filt', 'filt_guided', 'transpose_u16')
_RESAMPLE_KERNEL_NAMES = ('vert', 'horiz')


def _rw_buf(gpu, nbytes):
    return gpu.cl.Buffer(gpu.ctx, gpu.mf.READ_WRITE, max(1, nbytes))


def _ro_host_buf(gpu, arr, dtype=None):
    host = np.ascontiguousarray(arr) if dtype is None else np.ascontiguousarray(arr, dtype=dtype)
    return gpu.cl.Buffer(gpu.ctx, gpu.mf.READ_ONLY | gpu.mf.COPY_HOST_PTR, hostbuf=host)


def _alloc_upload_ring(gpu, src_bytes, ping_pong):
    """Allocate 1 or 2 READ_ONLY source buffers and an optional overlapped uploader."""
    nbytes = max(1, src_bytes)
    bufs = tuple(gpu.cl.Buffer(gpu.ctx, gpu.mf.READ_ONLY, nbytes) for _ in range(2 if ping_pong else 1))
    uploader = (
        _PinnedUploader(gpu.cl, gpu.ctx, gpu.q, getattr(gpu, 'tq', None), 2, nbytes)
        if ping_pong else None)
    return bufs, uploader


def _alloc_fill_bboxes(gpu, kern_name, idx_buf, count, height, width):
    """Allocate, initialize, and run active-bbox kernel, returning the 5 device buffers."""
    bufs = tuple(_rw_buf(gpu, count * 4) for _ in range(5))
    for buf, fill in zip(bufs, (0, height, 0, width, 0)):
        gpu.cl.enqueue_fill_buffer(gpu.q, buf, np.uint32(fill), 0, count * 4)
    gpu._run(gpu.k[kern_name], (width, height), idx_buf, *bufs, np.int32(height), np.int32(width))
    return bufs


def _gf_host_staging(frames, shape, img_resize, out_bytes, readback_bytes, label, should_cancel):
    """Compute host staging budget for GF/GFG GPU pipelines and verify admission."""
    from core import resource_policy
    from fusion_methods.openfocus_ab import _check_cancel

    snapshot = resource_policy.probe_memory()
    host_budget = resource_policy.ram_ceiling(snapshot)
    source_peak = src_bytes = 0
    for frame in frames:
        _check_cancel(should_cancel)
        source_peak = max(source_peak, _gf_source_staging_bytes(frame, shape, img_resize))
        src_bytes = max(src_bytes, _gf_frame_upload_bytes(frame, shape, img_resize))
    staging = max(source_peak, out_bytes + readback_bytes) + _WORKSPACE_RESERVE_BYTES
    if staging > host_budget:
        raise GpuError(f'{label} staging exceeds the host memory budget '
                       f'({staging >> 20} MiB needed, {host_budget >> 20} MiB available)')
    return snapshot, host_budget, source_peak, src_bytes, staging


def _prepare_gf_upload(source, height, width, img_resize, resize, label, cancelled):
    """Resolve, validate, and optionally resize one frame for OpenCL upload."""
    from core.source_frames import resolve_frame, without_source_cache_growth, without_storing_resolved_frames
    from fusion_methods.openfocus_ab import _check_cancel

    _check_cancel(cancelled)
    with without_source_cache_growth(), without_storing_resolved_frames():
        raw = resolve_frame(source, should_cancel=cancelled)
    _check_cancel(cancelled)
    _check_float_frame(raw)
    if resize:
        host_src = _prepare_resized_f32(raw, img_resize)
        return host_src, 3, _upload_kind(host_src.dtype), 0
    channels, dtype = _validate_and_normalize_dtype(raw, height, width, label)
    host_src, bgr_rev = _prepare_gpu_upload(raw, dtype)
    del raw
    return host_src, channels, _upload_kind(dtype), (1 if bgr_rev else 0)


from fusion_methods._openfocus_gpu_dispatch import (  # noqa: E402,F401
    gf_prepare_run as _gf_prepare_run,
    gf_readback_output as _gf_readback_output,
)


def _run_transpose(q, kernel, tiled, src, dst, w, h, wait_for=None):
    if tiled:
        kernel(q, (((w + 15) // 16) * 16, ((h + 15) // 16) * 16), (16, 16), src, dst, np.int32(w), np.int32(h), wait_for=wait_for)
    else:
        kernel(q, (w, h), None, src, dst, np.int32(w), np.int32(h), wait_for=wait_for)


def _direct_output_target(target, dtype, shape):
    direct = (isinstance(target, np.ndarray) and target.dtype == dtype
              and target.shape == tuple(shape) and target.flags.c_contiguous and target.flags.writeable)
    return direct, (target if direct else np.empty(shape, dtype=dtype))


def _get_or_build_merge_program(cl, device):
    global _PROGRAM_CACHE, _DEPTH_PROGRAM_CACHE
    key = _device_cache_key(device)
    with _cache_lock:
        ctx = _get_shared_context(cl, device)
        if _PROGRAM_CACHE is not None and _PROGRAM_CACHE[0] == key and _PROGRAM_CACHE[1] is ctx:
            return _PROGRAM_CACHE[1:]
        queue = cl.CommandQueue(ctx, device=device)
        program = _build_cached_program(cl, device, ctx, _MERGE_KERNEL)
        kernels = {name: cl.Kernel(program, name) for name in _MERGE_KERNEL_NAMES}
        _PROGRAM_CACHE, _DEPTH_PROGRAM_CACHE = (key, ctx, queue, program, kernels), None
        return ctx, queue, program, kernels


def _get_or_build_depth_program(cl, device, context):
    global _DEPTH_PROGRAM_CACHE
    key = (_device_cache_key(device), id(context))
    with _cache_lock:
        if _DEPTH_PROGRAM_CACHE is not None and _DEPTH_PROGRAM_CACHE[0] == key:
            return _DEPTH_PROGRAM_CACHE[1:]
        source = _DEPTH_K + _RESAMPLE_K + _PREVIEW_KERNEL.format(type='ushort')
        program, tiled = _build_filter_program(cl, device, context, source)
        depth_k = {name: cl.Kernel(program, name) for name in _DEPTH_KERNEL_NAMES}
        filter_k = {name: cl.Kernel(program, name) for name in _FILTER_KERNEL_NAMES}
        resample_k = {name: cl.Kernel(program, name) for name in _RESAMPLE_KERNEL_NAMES}
        _DEPTH_PROGRAM_CACHE = (key, program, depth_k, filter_k, resample_k, tiled)
        return program, depth_k, filter_k, resample_k, tiled


def _invalidate_program_cache(context=None):
    global _PROGRAM_CACHE, _DEPTH_PROGRAM_CACHE, _TRANSFER_QUEUE_CACHE
    with _cache_lock:
        _PROGRAM_CACHE = _DEPTH_PROGRAM_CACHE = None
    with _transfer_queue_lock:
        _TRANSFER_QUEUE_CACHE = None
    _invalidate_shared_context(context)


def warm_programs():
    """Build the fusion programs and the deferred warp's while no render waits."""
    try:
        import pyopencl as cl
        from core._perspective_gpu import warm_programs as warm_warp_programs

        device = _device(cl)
        if device is None:
            return False
        context = _get_or_build_merge_program(cl, device)[0]
        _get_or_build_depth_program(cl, device, context)
        return warm_warp_programs()
    except Exception as exc:
        get_logger(__name__).debug('OpenCL programs wait for the first render: %s', exc)
        return False


_MERGE_KERNEL = r'''
__kernel void activity(__global const ushort *gray, __global const ushort *fine, __global ushort *out) {
    size_t i = get_global_id(0);
    ulong g = gray[i], f = fine[i], maximum = max(g, f);
    ulong denom = ((maximum * 100ul * 0x80008001ul) >> 32) >> 15;
    out[i] = (ushort)min(65535ul, 110ul * (g > f ? g - f : f - g) / (denom + 10ul));
}

#define DEFINE_MERGE_IMPL(NAME, IMG_T, DEPTH_T, CHECK_BOUNDS, BGR_REV, EXTRA_ARG, OFF_EXPR) \
__kernel void NAME(__global ushort *acc, __global const IMG_T *img, \
                   __global const DEPTH_T *depth, const ulong n_pixels, const int channels, \
                   const int step, const int index, const int scale, const int first EXTRA_ARG) { \
    size_t i = get_global_id(0); if (i >= n_pixels) return; \
    size_t pixel = (OFF_EXPR) + i; \
    int weight = 1024; \
    if (!first) { \
        long code = (long)depth[pixel]; \
        if (CHECK_BOUNDS && (code < 0 || code > 131070)) return; \
        long delta = code - (long)step * index; \
        if (delta >= 0) { if (delta > step) return; } \
        else { \
            if (delta <= -step) return; \
            weight = 1024 - (int)(((-delta) << 10) / step); \
            if (weight <= 0) return; \
        } \
    } \
    for (int c = 0; c < channels; ++c) { \
        size_t dk = pixel * channels + c, sk = BGR_REV ? (i * 3 + (2 - c)) : (i * channels + c); \
        int value = (int)img[sk] * scale; \
        acc[dk] = (weight == 1024) ? (ushort)value \
                                   : (ushort)(((int)acc[dk] * (1024 - weight) + value * weight) >> 10); \
    } \
}
#define _NO_ARG
#define _OFF_ARG , const ulong pixel_offset
#define DEFINE_MERGE(NAME, IMG_T, DEPTH_T, CHECK_BOUNDS, BGR_REV) \
    DEFINE_MERGE_IMPL(NAME, IMG_T, DEPTH_T, CHECK_BOUNDS, BGR_REV, _NO_ARG, 0ul) \
    DEFINE_MERGE_IMPL(NAME##_band, IMG_T, DEPTH_T, CHECK_BOUNDS, BGR_REV, _OFF_ARG, pixel_offset)

DEFINE_MERGE(merge, ushort, long, 1, 0)
DEFINE_MERGE(merge_u8_i64, uchar, long, 1, 0)
DEFINE_MERGE(merge_u16_u16, ushort, ushort, 0, 0)
DEFINE_MERGE(merge_u8_u16, uchar, ushort, 0, 0)
DEFINE_MERGE(merge_bgr_rev, ushort, long, 1, 1)
DEFINE_MERGE(merge_u8_i64_bgr_rev, uchar, long, 1, 1)
DEFINE_MERGE(merge_u16_u16_bgr_rev, ushort, ushort, 0, 1)
DEFINE_MERGE(merge_u8_u16_bgr_rev, uchar, ushort, 0, 1)

__kernel void merge_out_u8(__global const ushort *acc, __global uchar *dst,
                           const ulong offset, const ulong count) {
    size_t i = get_global_id(0);
    if (i < count) dst[i] = (uchar)(acc[offset + i] >> 8);
}
__kernel void merge_acc_to_f32(__global const ushort *acc, __global float *dst,
                               const int n, const int u8) {
    size_t i = get_global_id(0);
    if (i < n) dst[i] = u8 ? (float)(acc[i] >> 8) : (float)acc[i] * (1.0f / 257.0f);
}

__kernel void preview_sample(__global const ushort *acc, __global uchar *dst,
                             const int src_w, const int src_h, const int dst_w, const int dst_h,
                             const int channels) {
    int x = get_global_id(0), y = get_global_id(1);
    if (x >= dst_w || y >= dst_h) return;
    int x0 = (int)((long)x * src_w / dst_w), x1 = (int)((long)(x + 1) * src_w / dst_w);
    int y0 = (int)((long)y * src_h / dst_h), y1 = (int)((long)(y + 1) * src_h / dst_h);
    if (x1 <= x0) x1 = x0 + 1;
    if (y1 <= y0) y1 = y0 + 1;
    ulong total = (ulong)(x1 - x0) * (ulong)(y1 - y0);
    for (int c = 0; c < channels; ++c) {
        ulong sum = 0;
        for (int yy = y0; yy < y1; ++yy)
            for (int xx = x0; xx < x1; ++xx)
                sum += acc[((ulong)yy * src_w + xx) * channels + c];
        dst[((ulong)y * dst_w + x) * channels + c] = (uchar)min(255ul, (sum * 255ul) / (total * 65535ul));
    }
}
'''

_MERGE_KERNEL_ATTRS = (
    ('activity_kernel', 'activity'), ('kernel', 'merge'),
    ('merge_u8_i64_kernel', 'merge_u8_i64'), ('merge_u16_u16_kernel', 'merge_u16_u16'),
    ('merge_u8_u16_kernel', 'merge_u8_u16'), ('kernel_bgr_rev', 'merge_bgr_rev'),
    ('merge_u8_i64_bgr_rev_kernel', 'merge_u8_i64_bgr_rev'),
    ('merge_u16_u16_bgr_rev_kernel', 'merge_u16_u16_bgr_rev'),
    ('merge_u8_u16_bgr_rev_kernel', 'merge_u8_u16_bgr_rev'), ('merge_out_u8_kernel', 'merge_out_u8'),
    ('kernel_band', 'merge_band'), ('merge_u8_i64_band_kernel', 'merge_u8_i64_band'),
    ('merge_u16_u16_band_kernel', 'merge_u16_u16_band'), ('merge_u8_u16_band_kernel', 'merge_u8_u16_band'),
    ('kernel_bgr_rev_band', 'merge_bgr_rev_band'), ('merge_u8_i64_bgr_rev_band_kernel', 'merge_u8_i64_bgr_rev_band'),
    ('merge_u16_u16_bgr_rev_band_kernel', 'merge_u16_u16_bgr_rev_band'), ('merge_u8_u16_bgr_rev_band_kernel', 'merge_u8_u16_bgr_rev_band'),
    ('merge_acc_to_f32_kernel', 'merge_acc_to_f32'),
    ('preview_sample_kernel', 'preview_sample'),
)


class Merge:
    """A bounded merge workspace on the process's OpenCL context."""

    def __init__(self, width, channels, *, device_ingest=None, device_epilogue=None):
        try:
            import pyopencl as cl
            from core import resource_policy
            from core.multi_focus_fusion import memory_budget_bytes

            device = _device(cl)
            if device is None:
                raise GpuError('No available OpenCL GPU')
            row = int(width) * (8 + 5 * int(channels))
            budget = min(int(memory_budget_bytes()),
                         int(resource_policy.frame_ram_budget(resource_policy.probe_resources())),
                         int(device.global_mem_size) // 4, 16 * 1024 * 1024)
            rows = min(512, budget // max(1, 2 * row),
                       int(device.max_mem_alloc_size) // max(1, int(width) * max(8, 2 * int(channels))))
            if rows < 1 or width <= 0 or channels <= 0:
                raise GpuError('GPU merge workspace exceeds the resource budget')
            self.cl, self.device = cl, device
            self.context, self.queue, self.program, kernels = _get_or_build_merge_program(cl, device)
            self.transfer_queue = _get_transfer_queue(cl, device, self.context)
            self.device_name = opencl_device_name(device)
            for attr, kname in _MERGE_KERNEL_ATTRS:
                setattr(self, attr, kernels[kname])
            self.depth_program = None
            self._reset_merge_state()
            self.rows = rows
            self.failed = self.used = False
            self.device_ingest, self.device_epilogue = device_ingest, device_epilogue
            self._device_work = self._device_codes = self._device_base = None
            self._device_out = None
        except GpuError:
            raise
        except Exception as exc:
            raise GpuError('OpenCL GPU initialization failed') from exc

    def _reset_merge_state(self):
        self._merge_acc = self._merge_depth = self._merge_src = self._merge_src_alt = None
        self._merge_src_bytes = self._merge_src_alt_bytes = self._merge_slot = self._merge_unified_bytes = 0
        self._merge_uploader, self._merge_uploader_bytes = None, 0
        self._merge_slot_events, self._merge_slot_hosts = [None, None], [None, None]
        self._merge_ping_pong = self._merge_u16_depth = self._merge_needs_drain = False

    def _drain_queue(self):
        ctx = getattr(self, 'context', None)
        _drain_command_queue(getattr(self, 'transfer_queue', None), ctx, _invalidate_program_cache)
        _drain_command_queue(getattr(self, 'queue', None), ctx, _invalidate_program_cache)

    def _handle_gpu_error(self, exc, message):
        if hasattr(self, 'cl') and isinstance(exc, (self.cl.Error, MemoryError)):
            _invalidate_program_cache(getattr(self, 'context', None))
        self._drain_queue()
        raise GpuError(message) from exc

    def acquire(self, should_cancel):
        from fusion_methods.openfocus_ab import _check_cancel
        while not _device_lock.acquire(timeout=0.1):
            _check_cancel(should_cancel)
        try:
            _check_cancel(should_cancel)
        except BaseException:
            _device_lock.release()
            raise

    def release(self):
        _device_lock.release()

    def _vram_cap(self):
        from core import resource_policy
        if self.device.host_unified_memory:
            return int(self.device.global_mem_size), True
        memory = _free_vram(self.device)
        if memory is None:
            return None, False
        snap = replace(resource_policy.probe_resources(), free_vram=memory[0], total_vram=memory[1])
        return min(int(self.device.global_mem_size) // 2, resource_policy.vram_budget(snap)), False

    def full_depth(self, frames, shape, img_resize, kernel_size, smoothing,
                   feather, should_cancel, progress_callback, *, live_preview=None,
                   preserve_detail: bool = True, half_resolution: bool = True):
        """Run the PR depth stages only when all resident planes fit the job."""
        from core import resource_policy
        from core.multi_focus_fusion import memory_budget_bytes
        from core.source_frames import SourceFrame, frame_has_mapped_pixels, frame_resolution_bytes

        height, width = map(int, shape[:2])
        if min(height, width) < (2 if half_resolution else 1):
            return None
        preserve_detail = preserve_detail and half_resolution
        pixels, (oh, ow) = height * width, ((height // 2, width // 2) if half_resolution else (height, width))
        axes_bytes = ((height + width + oh + ow) * (8 * 12 + 8)) if half_resolution else 0
        host_budget = min(int(memory_budget_bytes()),
                          int(resource_policy.ram_ceiling(resource_policy.probe_resources())))
        from fusion_methods._gpu_ingest_helper import depth_passthrough_ingest, ingest_raw_upload_bytes
        from fusion_methods._openfocus_gpu_dispatch import half_jpeg_depth_eligible
        half_jpeg = half_resolution and half_jpeg_depth_eligible(frames, img_resize, preserve_detail)
        depth_ingest = depth_passthrough_ingest(self.device_ingest, frames, img_resize, height, width, half_jpeg=half_jpeg)
        source_peak = max_src_bytes = 0
        if half_jpeg:
            source_peak, max_src_bytes = oh * ow * 6, oh * ow * 2
        elif depth_ingest is not None and not getattr(depth_ingest, 'is_streaming', False):
            max_src_bytes, source_peak = ingest_raw_upload_bytes(frames)
        else:
            for frame in frames:
                if (img_resize is None and not getattr(self.device_ingest, 'passthrough', False)
                        and type(frame) is SourceFrame and not frame.transforms and frame.scale == 1.0
                        and frame.orientation == 1 and frame.linear_metadata is None
                        and frame.ndim == 3 and frame.shape[2] == 3
                        and frame.dtype in (np.uint8, np.uint16)
                        and (frame._rgb_tiff_offset is not None or frame._direct_tiff_hint is not None)):
                    max_src_bytes = max(max_src_bytes, pixels * 2); source_peak = max(source_peak, pixels * 2); continue
                res = max(frame_resolution_bytes(frame), frame.nbytes) if frame_has_mapped_pixels(frame) else frame_resolution_bytes(frame)
                if img_resize is None and getattr(frame, 'dtype', None) in (np.uint8, np.uint16):
                    if isinstance(frame, np.ndarray):
                        working = frame.nbytes * (1 if (frame.flags.c_contiguous or (frame.ndim == 3 and frame.shape[2] == 3 and frame[..., ::-1].flags.c_contiguous)) else 2)
                    else:
                        working = (0 if frame._rgb_tiff_offset is None else frame.nbytes) if type(frame) is SourceFrame else frame.nbytes * 2
                    max_src_bytes = max(max_src_bytes, int(frame.nbytes))
                else:
                    channels = 1 if frame.ndim == 2 else int(frame.shape[2])
                    source_codes, target_codes = int(frame.size) * 4, pixels * channels * 4
                    working = max(target_codes + pixels * 4, pixels * 6)
                    if img_resize is not None and frame.dtype.kind != 'f':
                        working = max(working, 2 * source_codes + target_codes, source_codes + 2 * target_codes)
                    else:
                        resized = img_resize is not None
                        rows = min(128, height if resized else frame.shape[0])
                        row_size = (width if resized else frame.shape[1]) * channels
                        working = max(working, target_codes + (target_codes if resized else 0) + 2 * rows * row_size * max(4, frame.dtype.itemsize),
                                      (source_codes + target_codes) if resized else 0)
                source_peak = max(source_peak, res + working)

        final_staging = max(pixels * 2 + oh * ow * 2, oh * ow * (2 + np.dtype(np.intp).itemsize))
        host_staging = max(source_peak, final_staging + axes_bytes) + _WORKSPACE_RESERVE_BYTES + getattr(getattr(self, 'background', None), 'host_bytes', 0)
        stream_ch = 1 if frames[0].ndim == 2 else int(frames[0].shape[2])
        is_stream = depth_ingest is not None
        fused_gray = is_stream and getattr(depth_ingest, 'interpolation', None) == 'lanczos' and all(getattr(f, 'dtype', None) in (np.uint8, np.uint16) for f in frames)
        stream_extra = (0 if fused_gray else ((oh * ow * 4) if half_jpeg else (pixels * stream_ch * 6))) if is_stream else 0
        vram_need = (pixels * (24 if preserve_detail else 17) if half_resolution else pixels * 28) + max_src_bytes + axes_bytes + stream_extra + _WORKSPACE_RESERVE_BYTES
        if (host_staging > host_budget
                or max(pixels * 8, max_src_bytes, max(height, width) * 64) > int(self.device.max_mem_alloc_size)):
            _LOG.info('OpenFocus full GPU depth exceeds the job memory budget')
            return None

        class CallbackFailure(BaseException):
            pass

        def progress(index, total):
            if progress_callback is not None:
                try:
                    progress_callback(index, total)
                except BaseException as exc:
                    raise CallbackFailure() from exc

        self.acquire(should_cancel)
        try:
            vram_cap, unified = self._vram_cap()
            if unified:
                host_staging += vram_need
                if host_staging > host_budget or vram_need > vram_cap:
                    _LOG.info('OpenFocus full GPU depth exceeds unified memory budget')
                    return None
            elif vram_cap is None or vram_need > vram_cap:
                _LOG.info('OpenFocus full GPU depth %s',
                          'has no verified free VRAM reading' if vram_cap is None else 'exceeds the free VRAM budget')
                return None
            try:
                depth_prog, depth_k, filt_k, resamp_k, tiled = _get_or_build_depth_program(self.cl, self.device, self.context)
                self.depth_program = depth_prog
                prefetch_slots = _frame_prefetch.prefetch_window(host_budget, host_staging, source_peak, len(frames))
                extra_host, extra_vram = max(max_src_bytes, pixels * 2), max(max_src_bytes, pixels * 2) + pixels * 2
                vram_ok, enough = (vram_need + extra_vram) <= vram_cap, len(frames) >= 2
                fits = lambda slots: enough and vram_ok and host_staging + slots * source_peak + 2 * extra_host + (extra_vram if unified else 0) <= host_budget
                ping_pong = fits(prefetch_slots)
                if not ping_pong and prefetch_slots >= 2 and fits(prefetch_slots - 1):
                    prefetch_slots, ping_pong = prefetch_slots - 1, True
                engine = _GpuB(self, img_resize, depth_kernels=depth_k, filter_kernels=filt_k, resample_kernels=resamp_k, tiled_transpose=tiled)
                engine._prefetch_slots, engine._ping_pong = prefetch_slots, ping_pong
                engine._max_upload_bytes, engine._unified_memory, engine._decode_item_bytes = extra_host, unified, source_peak
                kw = {'prefetch': prefetch_slots > 0, 'live_preview': live_preview,
                      **({} if preserve_detail else {'preserve_detail': False}), **({} if half_resolution else {'half_resolution': False}), **({'half_jpeg': True} if half_jpeg else {})}
                return engine.depth(frames, kernel_size, smoothing, feather, shape, len(frames), should_cancel, progress, **kw)
            except CallbackFailure as exc:
                self._drain_queue()
                raise exc.__cause__ from None
            except (self.cl.Error, MemoryError) as exc:
                _invalidate_program_cache(self.context)
                self._drain_queue()
                raise GpuError('OpenCL GPU depth failed') from exc
            except BaseException:
                self._drain_queue()
                raise
        finally:
            self.depth_program = None
            self.release()

    def activity(self, gray, fine, output):
        gb = fb = ob = None
        try:
            cl, mf = self.cl, self.cl.mem_flags
            source = np.ascontiguousarray(gray, dtype=np.uint16)
            filtered = np.ascontiguousarray(fine, dtype=np.uint16)
            result = np.empty(source.shape, dtype=np.uint16)
            gb = cl.Buffer(self.context, mf.READ_ONLY | mf.COPY_HOST_PTR, hostbuf=source)
            fb = cl.Buffer(self.context, mf.READ_ONLY | mf.COPY_HOST_PTR, hostbuf=filtered)
            ob = cl.Buffer(self.context, mf.WRITE_ONLY, result.nbytes)
            self.activity_kernel(self.queue, (source.size,), None, gb, fb, ob)
            cl.enqueue_copy(self.queue, result, ob, is_blocking=True)
        except Exception as exc:
            self._handle_gpu_error(exc, 'OpenCL GPU depth activity failed')
        finally:
            _release_buffers(gb, fb, ob)
        output[...] = result

    def begin_merge(self, depth, shape, should_cancel):
        """Reserve a whole-image merge, or leave the bounded band path in use."""
        from core import resource_policy
        from core.multi_focus_fusion import memory_budget_bytes
        from fusion_methods._openfocus_gpu_post import device_workspace_sizes

        height, width = shape[:2]
        channels = 1 if len(shape) == 2 else shape[2]
        pixels = int(height) * int(width)
        u16_depth = getattr(depth, 'dtype', None) == np.uint16
        depth_bytes = 2 if u16_depth else 8
        # Validate the ingest plan before anything is allocated: the workspace
        # contract below depends on it, and a crop mismatch drops both device
        # plans for the whole merge.
        if (self.device_ingest is not None and self.device_ingest.chain is not None
                and self.device_ingest.dst_shape(height, width) != (height, width)):
            self.device_ingest = self.device_epilogue = None
        sizes = device_workspace_sizes(self.device_ingest, self.device_epilogue,
                                       height, width, channels, code_bytes=2)
        required = pixels * (depth_bytes + 2 * channels) + sum(sizes)
        host = min(int(memory_budget_bytes()),
                   int(resource_policy.ram_ceiling(resource_policy.probe_resources())))
        # One source slot beside the depth codes is the minimum host staging; a
        # second slot only enables overlapped uploads and is taken when it fits.
        host_staging = pixels * max(depth_bytes, 2 * channels) + _WORKSPACE_RESERVE_BYTES
        single = max(pixels * max(depth_bytes, 2 * channels), max(sizes, default=0))
        if host_staging > host or single > int(self.device.max_mem_alloc_size):
            return False
        self.acquire(should_cancel)
        try:
            extra_src = pixels * channels * 2
            unified_bytes = 0
            vram_cap, unified = self._vram_cap()
            if unified:
                # The resident source slots occupy device budget beside the
                # depth codes, the accumulator and the workspace planes.
                ping_pong = (required + 2 * extra_src + host_staging <= host
                             and required + 2 * extra_src <= vram_cap)
                unified_bytes = extra_src * (2 if ping_pong else 1)
                admitted = (required + extra_src + host_staging <= host
                            and required + unified_bytes <= vram_cap)
            else:
                admitted = (vram_cap is not None
                            and required + extra_src + _WORKSPACE_RESERVE_BYTES <= vram_cap)
                ping_pong = (admitted and host_staging + extra_src <= host
                             and required + 2 * extra_src + _WORKSPACE_RESERVE_BYTES <= vram_cap)
            if not admitted:
                self.release()
                return False
            cl = self.cl
            codes = np.ascontiguousarray(depth, dtype=np.uint16 if u16_depth else np.int64)
            self._reset_merge_state()
            self._merge_ping_pong = ping_pong
            self._merge_unified_bytes = unified_bytes
            self._merge_depth = cl.Buffer(self.context, cl.mem_flags.READ_ONLY | cl.mem_flags.COPY_HOST_PTR,
                                          hostbuf=codes)
            self._merge_acc = cl.Buffer(self.context, cl.mem_flags.READ_WRITE, pixels * channels * 2)
            self._merge_shape, self._merge_u16_depth = shape, u16_depth
            if self.device_ingest is not None and self.device_ingest.chain is not None:
                chain = self.device_ingest.chain
                if not (self.device_ingest.interpolation == 'lanczos' and (self.device_epilogue is None or self.device_epilogue.base_frame_index is None)):
                    self._device_work = chain._buffer(pixels * channels * 4, chain.mf.READ_WRITE)
                    self._device_codes = chain._buffer(pixels * channels * 2, chain.mf.READ_WRITE)
                if self.device_epilogue is not None:
                    self._device_out = chain._buffer(pixels * channels * np.dtype(self.device_epilogue.out_dtype).itemsize, chain.mf.WRITE_ONLY)
                    if self.device_epilogue.base_frame_index is not None:
                        bh, bw, bc = self.device_epilogue.base_small_shape(height, width, channels)
                        self._device_base = chain._buffer(bh * bw * bc * 4, chain.mf.READ_WRITE)
            return True
        except BaseException as exc:
            if hasattr(self, 'cl') and isinstance(exc, (self.cl.Error, MemoryError)):
                _invalidate_program_cache(getattr(self, 'context', None))
            self._drain_queue()
            self._release_merge_buffers()
            self.release()
            if not isinstance(exc, Exception):
                raise
            raise GpuError('OpenCL GPU merge allocation failed') from exc

    def _flush_merge_slots(self):
        uploader = getattr(self, '_merge_uploader', None)
        if uploader is not None:
            uploader.finish()
        events, hosts = getattr(self, '_merge_slot_events', None), getattr(self, '_merge_slot_hosts', None)
        if events is not None:
            for slot in (0, 1):
                if events[slot] is not None:
                    _wait_event(events[slot])
                    events[slot] = None
                if hosts is not None:
                    hosts[slot] = None

    def resident_frame(self, frame, index, count, scale): self._resident_frame_impl(frame, index, count, scale, band=None)
    def resident_frame_band(self, frame, index, count, scale, band): self._resident_frame_impl(frame, index, count, scale, band=band)

    def _resident_frame_impl(self, frame, index, count, scale, *, band):
        try:
            cl = self.cl
            height, width = self._merge_shape[:2]
            is_u8 = getattr(frame, 'dtype', None) == np.uint8
            if band is not None and self.device_ingest is None:
                y0, y1 = int(band[0]), int(band[1])
                if not 0 <= y0 < y1 <= height: raise ValueError(f'openfocus B band {band!r} out of bounds for height {height}')
                if frame.shape[0] == height: frame = frame[y0:y1]
                elif frame.shape[0] != y1 - y0: raise ValueError(f'openfocus B band {band!r} does not match frame height {frame.shape[0]}')
                if frame.shape[1] != width or (1 if frame.ndim == 2 else frame.shape[2]) != (1 if len(self._merge_shape) == 2 else self._merge_shape[2]): raise ValueError(f'openfocus B frame {tuple(frame.shape)} does not match merge shape {tuple(self._merge_shape)}')
                band = (y0, y1)
            image, bgr_rev = _prepare_gpu_upload(frame, np.uint8 if is_u8 else np.uint16)
            channels = 1 if image.ndim == 2 else image.shape[2]; upload_bytes = image.nbytes
            kern_table = (('merge_u8_u16_kernel', 'merge_u16_u16_kernel', 'merge_u8_u16_bgr_rev_kernel', 'merge_u16_u16_bgr_rev_kernel')
                          if self._merge_u16_depth else
                          ('merge_u8_i64_kernel', 'kernel', 'merge_u8_i64_bgr_rev_kernel', 'kernel_bgr_rev'))
            kern = getattr(self, kern_table[(2 if bgr_rev else 0) + (0 if is_u8 else 1)])
            ping_pong = bool(getattr(self, '_merge_ping_pong', False)); slot = self._merge_slot if ping_pong else 0
            prev_ev, uploader = None, getattr(self, '_merge_uploader', None)
            if ping_pong:
                self._merge_slot ^= 1
                prev_ev = self._merge_slot_events[slot]
                if prev_ev is not None and (uploader is None or not uploader.separate_queue):
                    _wait_event(prev_ev)
                    self._merge_slot_events[slot] = self._merge_slot_hosts[slot] = prev_ev = None
            src_attr = '_merge_src' if slot == 0 else '_merge_src_alt'
            bytes_attr = '_merge_src_bytes' if slot == 0 else '_merge_src_alt_bytes'
            src_buf = getattr(self, src_attr, None)
            if src_buf is None or getattr(self, bytes_attr, 0) < image.nbytes:
                if prev_ev is not None:
                    _wait_event(prev_ev)
                    self._merge_slot_events[slot] = self._merge_slot_hosts[slot] = prev_ev = None
                _release_buffers(src_buf)
                setattr(self, src_attr, None)
                setattr(self, bytes_attr, 0)
                src_buf = cl.Buffer(self.context, cl.mem_flags.READ_ONLY, max(1, image.nbytes))
                setattr(self, src_attr, src_buf)
                setattr(self, bytes_attr, image.nbytes)
            if ping_pong and (uploader is None or getattr(self, '_merge_uploader_bytes', 0) < upload_bytes):
                if uploader is not None: self._flush_merge_slots(); uploader.close(); self._merge_uploader = None; self._merge_uploader_bytes = 0
                uploader = self._merge_uploader = _PinnedUploader(cl, self.context, self.queue, getattr(self, 'transfer_queue', None), 2, upload_bytes); self._merge_uploader_bytes = upload_bytes
            self._merge_needs_drain = True
            if uploader is not None:
                upload = uploader.upload(slot, src_buf, image, wait_for=_event_wait_list(prev_ev))
                wait_upload = _event_wait_list(upload) if uploader.separate_queue else None
            else:
                upload = cl.enqueue_copy(self.queue, src_buf, async_upload_view(image), is_blocking=False)
                wait_upload = None
            step = 65535 // max(1, count - 1)
            img_buf, event = src_buf, None
            if self.device_ingest is not None:
                from fusion_methods._openfocus_gpu_lanczos import merge_device_ingest_frame
                event = merge_device_ingest_frame(
                    self, src_buf, image, index, step, scale, bgr_rev, is_u8, wait_upload, band=band)
                if event is None:
                    img_buf, kern = self._device_codes, getattr(self, kern_table[0 if is_u8 else 1])
            if event is None:
                if band is not None and self.device_ingest is None:
                    band_table = (('merge_u8_u16_band_kernel', 'merge_u16_u16_band_kernel', 'merge_u8_u16_bgr_rev_band_kernel', 'merge_u16_u16_bgr_rev_band_kernel')
                                  if self._merge_u16_depth else
                                  ('merge_u8_i64_band_kernel', 'kernel_band', 'merge_u8_i64_bgr_rev_band_kernel', 'kernel_bgr_rev_band'))
                    bkern = getattr(self, band_table[(2 if bgr_rev else 0) + (0 if is_u8 else 1)])
                    n_px, px_off = (band[1] - band[0]) * width, band[0] * width
                    event = _enqueue_kernel(
                        bkern, self.queue, (n_px,), None, self._merge_acc, img_buf, self._merge_depth,
                        np.uint64(n_px), np.int32(channels), np.int32(step), np.int32(index), np.int32(scale),
                        np.int32(index == 0), np.uint64(px_off), wait_for=wait_upload, pad=True)
                else:
                    event = _enqueue_kernel(
                        kern, self.queue, (height * width,), None, self._merge_acc, img_buf, self._merge_depth,
                        np.uint64(height * width), np.int32(channels), np.int32(step), np.int32(index),
                        np.int32(scale), np.int32(index == 0), wait_for=wait_upload, pad=True)
            if ping_pong and event is not None and hasattr(event, 'wait'):
                if hasattr(self.queue, 'flush'):
                    self.queue.flush()
                self._merge_slot_events[slot] = event
                self._merge_slot_hosts[slot] = (
                    (upload,) if (uploader is not None and uploader.pinned) else (image, upload)
                )
            else:
                event.wait()
                del upload
                self._merge_needs_drain = False
            self.used = True
        except Exception as exc:
            if getattr(self, '_merge_slot_events', None) is not None:
                self._merge_slot_events = [None, None]
            if getattr(self, '_merge_slot_hosts', None) is not None:
                self._merge_slot_hosts = [None, None]
            self._merge_needs_drain = False
            self._handle_gpu_error(exc, 'OpenCL GPU merge failed')

    def finish_merge(self, result):
        try:
            self._flush_merge_slots()
            direct, output = _direct_output_target(result, np.uint16, self._merge_shape)
            self.cl.enqueue_copy(self.queue, output, self._merge_acc, is_blocking=True)
            self._merge_needs_drain = False
        except Exception as exc:
            self._merge_needs_drain = False
            self._handle_gpu_error(exc, 'OpenCL GPU merge download failed')
        if not direct:
            result[...] = output

    def preview_sample(self, edge=512):
        """Box-downsample the live accumulator into a small u8 plane for preview."""
        shape = getattr(self, '_merge_shape', None)
        if shape is None or getattr(self, '_merge_acc', None) is None:
            return None
        height, width = int(shape[0]), int(shape[1])
        channels = 1 if len(shape) == 2 else int(shape[2])
        scale = min(1.0, edge / max(width, height))
        dst_w, dst_h = max(1, round(width * scale)), max(1, round(height * scale))
        try:
            out = np.empty((dst_h, dst_w, channels) if channels > 1 else (dst_h, dst_w), np.uint8)
            buf = self.cl.Buffer(self.context, self.cl.mem_flags.WRITE_ONLY, out.nbytes)
            _enqueue_kernel(
                self.preview_sample_kernel, self.queue, (dst_w, dst_h), None,
                self._merge_acc, buf, np.int32(width), np.int32(height),
                np.int32(dst_w), np.int32(dst_h), np.int32(channels),
            )
            self.cl.enqueue_copy(self.queue, out, buf, is_blocking=True)
            return out
        except Exception:
            _LOG.debug('OpenCL merge preview sample unavailable', exc_info=True)
            return None

    def finish_merge_device(self, output):
        """Run base correction + sharpen + quantize on the merge accumulator.

        The f32 conversion lands in the ingest workspace: its last producer
        completed on this queue, so the buffer is reused in place.  The
        quantized output is read back exactly once into ``output``.
        """
        plan = self.device_epilogue
        chain = plan.chain
        try:
            self._flush_merge_slots()
            _release_buffers(self._merge_src, self._merge_src_alt)
            self._merge_src = self._merge_src_alt = None
            self._merge_src_bytes = self._merge_src_alt_bytes = 0
            height, width = self._merge_shape[:2]
            channels = 1 if len(self._merge_shape) == 2 else self._merge_shape[2]
            samples = height * width * channels
            is_u8 = np.dtype(output.dtype) == np.uint8
            self._merge_needs_drain = True
            if self._device_base is None and not plan.sharpen_strength and not is_u8 and np.dtype(output.dtype) == np.float32:
                self.merge_acc_to_f32_kernel(self.queue, (samples,), None, self._merge_acc, self._device_out, np.int32(samples), np.int32(0))
                chain.epilogue_applied = True
            else:
                if self._device_work is None:
                    _release_buffers(self._merge_depth); self._merge_depth = None
                    self._device_work = chain._buffer(samples * 4, chain.mf.READ_WRITE)
                self.merge_acc_to_f32_kernel(self.queue, (samples,), None, self._merge_acc, self._device_work, np.int32(samples), np.int32(1 if is_u8 else 0))
                chain.apply_epilogue_on_device(self.queue, self._device_work, self._device_base, self._device_out,
                    height=height, width=width, channels=channels, sigma=plan.base_sigma, scale=plan.base_scale,
                    sharpen_strength=plan.sharpen_strength, out_dtype=output.dtype)
            self.cl.enqueue_copy(self.queue, output.reshape(-1), self._device_out, is_blocking=True)
            chain.readbacks += 1
            plan.applied = True
            self._merge_needs_drain = False
        except Exception as exc:
            self._merge_needs_drain = False
            self._handle_gpu_error(exc, 'OpenCL GPU merge epilogue failed')
    def finish_merge_u8(self, output):
        dst_buf = None
        try:
            self._flush_merge_slots()
            _release_buffers(self._merge_src, self._merge_src_alt)
            self._merge_src = self._merge_src_alt = None
            self._merge_src_bytes = self._merge_src_alt_bytes = 0
            direct, dest = _direct_output_target(output, np.uint8, self._merge_shape)
            flat = dest.reshape(-1)
            total = int(flat.size)
            chunk_bytes = min(max(1, total), _base._READBACK_BUFFER_BYTES)
            dst_buf = self.cl.Buffer(self.context, self.cl.mem_flags.WRITE_ONLY, chunk_bytes)
            kern, self._merge_needs_drain = self.merge_out_u8_kernel, True
            for start in range(0, total, chunk_bytes):
                region = flat[start:min(start + chunk_bytes, total)]
                kern(self.queue, (region.size,), None, self._merge_acc, dst_buf,
                     np.uint64(start), np.uint64(region.size))
                self.cl.enqueue_copy(self.queue, region, dst_buf, is_blocking=True)
            self._merge_needs_drain = False
        except Exception as exc:
            self._merge_needs_drain = False
            self._handle_gpu_error(exc, 'OpenCL GPU merge download failed')
        finally:
            _release_buffers(dst_buf)
        if not direct:
            output[...] = dest

    def _release_merge_buffers(self):
        """Release every buffer a merge may hold; the caller owns the lock."""
        uploader = getattr(self, '_merge_uploader', None)
        if uploader is not None:
            uploader.close()
        _release_buffers(self._merge_acc, self._merge_depth, self._merge_src,
                         getattr(self, '_merge_src_alt', None),
                         self._device_work, self._device_codes, self._device_base,
                         self._device_out)
        self._device_work = self._device_codes = self._device_base = None
        self._device_out = None
        self._reset_merge_state()

    def end_merge(self):
        if getattr(self, '_merge_needs_drain', False):
            self._drain_queue()
        self._release_merge_buffers()
        self.release()

    def band(self, accumulator, image, depth, index, step, scale, first):
        """Merge a band transactionally; failure leaves the accumulator intact."""
        ab = ib = db = None
        try:
            cl, mf = self.cl, self.cl.mem_flags
            acc = (np.zeros(accumulator.shape, dtype=np.uint16) if first
                   else np.ascontiguousarray(accumulator, dtype=np.uint16))
            img = np.ascontiguousarray(image, dtype=np.uint16)
            dep = np.ascontiguousarray(depth, dtype=np.int64)
            ab = cl.Buffer(self.context, mf.READ_WRITE | mf.COPY_HOST_PTR, hostbuf=acc)
            ib = cl.Buffer(self.context, mf.READ_ONLY | mf.COPY_HOST_PTR, hostbuf=img)
            db = cl.Buffer(self.context, mf.READ_ONLY | mf.COPY_HOST_PTR, hostbuf=dep)
            _enqueue_kernel(self.kernel, self.queue, (depth.size,), None, ab, ib, db, np.uint64(depth.size),
                            np.int32(1 if image.ndim == 2 else image.shape[2]),
                            np.int32(step), np.int32(index), np.int32(scale), np.int32(first), pad=True)
            result = np.empty_like(acc)
            cl.enqueue_copy(self.queue, result, ab, is_blocking=True)
        except Exception as exc:
            self._handle_gpu_error(exc, 'OpenCL GPU merge failed')
        finally:
            _release_buffers(ab, ib, db)
        accumulator[...] = result


_DEPTH_K = _CL_REFLECT_PRELUDE + r'''
__kernel void activity(__global const ushort* gray, __global const ushort* fine,
                       __global ushort* out, const int n) {
    int i = get_global_id(0); if (i >= n) return;
    ulong g = gray[i], f = fine[i], denom = ((max(g, f) * 100ul * 0x80008001ul) >> 32) >> 15;
    out[i] = (ushort)min(65535ul, (110ul * abs((long)(g - f))) / (denom + 10ul));
}
__kernel void init_activity(__global const ushort* a, __global ushort* depth,
                            __global ushort* votes, const uint count, const int n) {
    int i = get_global_id(0); if (i < n) { depth[i] = 0; votes[i] = (ushort)((uint)a[i] / count); }
}
__kernel void select_activity(__global const ushort* a, __global ushort* best, __global ushort* depth,
                              __global ushort* votes, const ushort code, const uint count, const int n) {
    int i = get_global_id(0); if (i >= n) return;
    uint v = a[i];
    votes[i] = (ushort)(((uint)votes[i] + v / count) & 65535u);
    if (v > (uint)best[i]) { best[i] = (ushort)v; depth[i] = code; }
}
__kernel void guide(__global const ushort* best, __global const float* lut, __global ushort* out, const int n) {
    int i = get_global_id(0); if (i >= n) return;
    float pos = (float)best[i] * (4095.0f / 65535.0f);
    int idx = min(4094, max(0, (int)pos));
    float frac = pos - (float)idx;
    out[i] = (ushort)min(65535.0f, max(0.0f, lut[idx] * (1.0f - frac) + lut[idx + 1] * frac));
}
__kernel void snap(__global ushort* depth, __global const long* lut, const int step, const int n) {
    int i = get_global_id(0); if (i >= n) return;
    int hh = step >> 1;
    long block = (long)depth[i], total = (long)hh + block, snapped = total - total % (long)step, d = block - snapped;
    long sv = ((abs(d) << 10) / (long)hh) * ((d < 0) ? -1L : 1L);
    long corr = (long)hh * lut[(int)min(1024L, (long)abs(sv))] * ((sv > 0) ? 1L : -1L);
    corr = (corr >= 0) ? (corr >> 10) : -((-corr) >> 10);
    depth[i] = (ushort)((snapped + corr) & 65535L);
}
__kernel void detail_pool(__global const ushort* gray, __global ushort* out,
                          const int H, const int W, const int OH, const int OW) {
    int x = get_global_id(0), y = get_global_id(1);
    if (x >= OW || y >= OH) return;
    int y0 = min(2 * y, H - 1), y1 = min(2 * y + 1, H - 1), x0 = min(2 * x, W - 1), x1 = min(2 * x + 1, W - 1);
    long a = gray[(size_t)y0 * W + x0], b = gray[(size_t)y0 * W + x1];
    long c = gray[(size_t)y1 * W + x0], d = gray[(size_t)y1 * W + x1];
    long mean = (a + b + c + d) / 4, vals[4] = {a, b, c, d}, energy = 0;
    for (int k = 0; k < 4; k++) {
        long v = vals[k], denom = ((max(v, mean) * 100L * 0x80008001L) >> 32) >> 15;
        energy += min(65535L, 110L * (long)abs(v - mean) / (denom + 10L));
    }
    out[(size_t)y * OW + x] = (ushort)(energy / 4);
}
__kernel void detail_smooth(__global const ushort* src, __global ushort* out, const int H, const int W) {
    int x = get_global_id(0), y = get_global_id(1);
    if (x >= W || y >= H) return;
    long total = 0;
    for (int dy = -2; dy <= 2; dy++) for (int dx = -2; dx <= 2; dx++)
        total += (long)src[(size_t)reflect101_idx(y + dy, H) * W + reflect101_idx(x + dx, W)];
    out[(size_t)y * W + x] = (ushort)(total / 25);
}
__kernel void detail_smooth_h(__global const ushort* src, __global uint* tmp, const int H, const int W) {
    int x = get_global_id(0), y = get_global_id(1);
    if (x >= W || y >= H) return;
    size_t row = (size_t)y * W;
    tmp[row + x] = (x >= 2 && x + 2 < W)
        ? ((uint)src[row + x - 2] + src[row + x - 1] + src[row + x] + src[row + x + 1] + src[row + x + 2])
        : ((uint)src[row + reflect101_idx(x - 2, W)] + src[row + reflect101_idx(x - 1, W)]
           + src[row + x] + src[row + reflect101_idx(x + 1, W)] + src[row + reflect101_idx(x + 2, W)]);
}
__kernel void detail_smooth_v(__global const uint* tmp, __global ushort* out, const int H, const int W) {
    int x = get_global_id(0), y = get_global_id(1);
    if (x >= W || y >= H) return;
    uint total = (y >= 2 && y + 2 < H)
        ? (tmp[(size_t)(y - 2) * W + x] + tmp[(size_t)(y - 1) * W + x] + tmp[(size_t)y * W + x]
           + tmp[(size_t)(y + 1) * W + x] + tmp[(size_t)(y + 2) * W + x])
        : (tmp[(size_t)reflect101_idx(y - 2, H) * W + x] + tmp[(size_t)reflect101_idx(y - 1, H) * W + x]
           + tmp[(size_t)y * W + x]
           + tmp[(size_t)reflect101_idx(y + 1, H) * W + x] + tmp[(size_t)reflect101_idx(y + 2, H) * W + x]);
    out[(size_t)y * W + x] = (ushort)(total / 25u);
}
#define DEFINE_GRAY(NAME, SRC_T) \
__kernel void NAME(__global const SRC_T* src, __global ushort* out, \
                   const int H, const int W, const int C, const int scale) { \
    int x = get_global_id(0), y = get_global_id(1); \
    if (x >= W || y >= H) return; \
    size_t p = (size_t)y * W + x, base = p * C; \
    if (C == 1) { out[p] = (ushort)((ulong)src[p] * (ulong)scale); return; } \
    if (C >= 3) out[p] = (ushort)((((ulong)src[base] + src[base + 1] + src[base + 2]) * (ulong)scale * 85ul) >> 8); \
    else out[p] = (ushort)((((ulong)src[base] + src[base + 1]) / 3ul) * (ulong)scale); \
}
DEFINE_GRAY(gray_u8, uchar)
DEFINE_GRAY(gray_u16, ushort)
__kernel void init_detail(__global ushort* second, __global ushort* winner, const int n) {
    int i = get_global_id(0); if (i < n) { second[i] = 0; winner[i] = 0; }
}
__kernel void detail_select(__global const ushort* a, __global ushort* best, __global ushort* second,
                            __global ushort* winner, const ushort code, const int n) {
    int i = get_global_id(0); if (i >= n) return;
    uint v = a[i];
    if (v > (uint)best[i]) { second[i] = best[i]; best[i] = (ushort)v; winner[i] = code; }
    else if (v > (uint)second[i]) second[i] = (ushort)v;
}
__kernel void detail_confidence(__global const ushort* coarse, __global const ushort* best,
                                __global ushort* second, const int n) {
    int i = get_global_id(0); if (i >= n) return;
    long top = (long)best[i], gap = top - (long)second[i];
    second[i] = (ushort)(top >= 128L && top > 4L * ((long)coarse[i] + 1L) && 2L * gap > top);
}
__kernel void confidence(__global ushort* best, __global const ushort* votes, const int n) {
    int i = get_global_id(0); if (i < n) best[i] = (ushort)abs((long)best[i] - (long)votes[i]);
}
__kernel void zero_u32(__global uint* buf, const int n) {
    int i = get_global_id(0); if (i < n) buf[i] = 0u;
}
__kernel void confidence_hist(__global ushort* best, __global const ushort* votes, __global uint* hist, const int n) {
    int i = get_global_id(0); if (i >= n) return;
    uint c = (uint)abs((int)best[i] - (int)votes[i]);
    best[i] = (ushort)c;
    atomic_inc(&hist[c]);
}
__kernel void apply_detail(__global ushort* depth, __global const ushort* mask,
                           __global const ushort* winner, const int n) {
    int i = get_global_id(0); if (i < n && mask[i]) depth[i] = winner[i];
}
'''

_RESAMPLE_K = r'''
__kernel void vert(__global const ushort* src, __global float* scratch, __global const long* idx,
                   __global const float* wt, __global const long* cnt, const int OH, const int SW) {
    int x = get_global_id(0), y = get_global_id(1);
    if (x >= SW || y >= OH) return;
    float acc = 0.0f;
    for (int t = 0, n = (int)cnt[y]; t < n; t++) acc = fma(wt[y * 8 + t], (float)src[idx[y * 8 + t] * SW + x], acc);
    scratch[(size_t)y * SW + x] = acc;
}
__kernel void horiz(__global const float* scratch, __global ushort* out, __global const long* idx,
                    __global const float* wt, __global const long* cnt, const int OH, const int OW, const int SW) {
    int x = get_global_id(0), y = get_global_id(1);
    if (x >= OW || y >= OH) return;
    float acc = 0.0f;
    for (int t = 0, n = (int)cnt[x]; t < n; t++) acc = fma(wt[x * 8 + t], scratch[(size_t)y * SW + idx[x * 8 + t]], acc);
    float rounded = acc + 0.5f;
    out[(size_t)y * OW + x] = (ushort)(rounded <= 0.0f ? 0 : (rounded >= 65535.0f ? 65535 : (int)rounded));
}
'''


class _Filter:
    """Unguided/guided IIR axis filter."""

    def __init__(self, cl, ctx, q, mf, prg, kernels=None, *, tiled_transpose=True):
        self.cl, self.ctx, self.q, self.mf, self.p = cl, ctx, q, mf, prg
        self.kernels = kernels if kernels is not None else {n: cl.Kernel(prg, n) for n in _FILTER_KERNEL_NAMES}
        self._bufs, self._tiled_transpose = {}, tiled_transpose

    def _transpose(self, src_buf, dst_buf, w, h, wait_for=None):
        _run_transpose(self.q, self.kernels['transpose_u16'], self._tiled_transpose, src_buf, dst_buf, w, h, wait_for=wait_for)

    def _bufs_for(self, h, w, guided):
        key = (h, w, guided)
        if key not in self._bufs:
            n = h * w
            self._bufs[key] = ((_rw_buf(self, n * (4 if guided else 2)),)
                               + tuple(_rw_buf(self, n * 2) for _ in range(3 if guided else 2)))
        return self._bufs[key]

    def _download(self, buf, shape):
        out = np.empty(shape, np.uint16)
        self.cl.enqueue_copy(self.q, out, buf, is_blocking=True)
        return out

    def run_buf(self, src_buf, out_buf, h, w, radius, *, wait_for=None):
        from fusion_methods.openfocus_depth import _weight
        if radius == 0:
            if src_buf is not out_buf:
                self.cl.enqueue_copy(self.q, out_buf, src_buf, wait_for=wait_for)
            return
        q = int(_weight(radius))
        t = (4096 - q) >> 1
        ta, tb, first = self._bufs_for(h, w, False)
        self._transpose(src_buf, ta, w, h, wait_for=wait_for)
        _enqueue_kernel(self.kernels['filt'], self.q, (h,), None, ta, tb, first, np.int32(w), np.int32(h), np.int32(max(1, min(int(radius), w))), np.uint32(q), np.uint32(t), pad=True)
        self._transpose(tb, ta, h, w)
        _enqueue_kernel(self.kernels['filt'], self.q, (w,), None, ta, out_buf, first, np.int32(h), np.int32(w), np.int32(max(1, min(int(radius), h))), np.uint32(q), np.uint32(t), pad=True)

    def axis_guided_buf(self, src_buf, guide_buf, out_buf, h, w, main, low, axis=0):
        from fusion_methods.openfocus_depth import _weight
        if main == 0:
            if src_buf is not out_buf:
                self.cl.enqueue_copy(self.q, out_buf, src_buf)
            return
        first, ta, tb, tg = self._bufs_for(h, w, True)
        tm, tl = (4096 - (int(_weight(main)) or 0)) >> 1, (4096 - int(_weight(low))) >> 1
        if axis == 1:
            self._transpose(src_buf, ta, w, h)
            self._transpose(guide_buf, tg, w, h)
            _enqueue_kernel(self.kernels['filt_guided'], self.q, (h,), None, ta, tg, tb, first, np.int32(w), np.int32(h), np.int32(max(1, min(int(main), w))), np.uint32(tm), np.uint32(tl), pad=True)
            self._transpose(tb, out_buf, h, w)
        else:
            _enqueue_kernel(self.kernels['filt_guided'], self.q, (w,), None, src_buf, guide_buf, out_buf, first, np.int32(h), np.int32(w), np.int32(max(1, min(int(main), h))), np.uint32(tm), np.uint32(tl), pad=True)

    def run(self, src, radius):
        h, w = src.shape
        ob = _rw_buf(self, h * w * 2)
        self.run_buf(_ro_host_buf(self, src, np.uint16), ob, h, w, radius)
        return self._download(ob, (h, w))

    def axis_guided(self, src, guide, main, low, axis=0):
        h, w = src.shape
        ob = _rw_buf(self, h * w * 2)
        self.axis_guided_buf(_ro_host_buf(self, src, np.uint16),
                             _ro_host_buf(self, guide, np.uint16), ob, h, w, main, low, axis=axis)
        return self._download(ob, (h, w))


class _HalfResample:
    def __init__(self, cl, ctx, q, mf, prg, kernels=None):
        self.cl, self.ctx, self.q, self.mf, self.p = cl, ctx, q, mf, prg
        self.kernels = kernels if kernels is not None else {n: cl.Kernel(prg, n) for n in _RESAMPLE_KERNEL_NAMES}
        self._cache, self._scratch = {}, {}

    def _axes(self, shape):
        if shape not in self._cache:
            from fusion_methods._openfocus_axes import half_gray_axes
            v, h = half_gray_axes(*shape)
            self._cache[shape] = (
                v, h, _ro_host_buf(self, v.indices, np.int64), _ro_host_buf(self, v.weights, np.float32),
                _ro_host_buf(self, v.counts, np.int64), _ro_host_buf(self, h.indices, np.int64),
                _ro_host_buf(self, h.weights, np.float32), _ro_host_buf(self, h.counts, np.int64),
            )
        return self._cache[shape]

    def _vb(self, OH, W):
        key = (OH, W)
        if key not in self._scratch:
            self._scratch[key] = _rw_buf(self, OH * W * 4)
        return self._scratch[key]

    def _dispatch_axes(self, src_buf, vb, out_buf, vix, vw, vc, hix, hw, hc, OH, OW, W, *, wait_for=None):
        _enqueue_kernel(self.kernels['vert'], self.q, (W, OH), None, src_buf, vb, vix, vw, vc,
                        np.int32(OH), np.int32(W), wait_for=wait_for, pad=True)
        _enqueue_kernel(self.kernels['horiz'], self.q, (OW, OH), None, vb, out_buf, hix, hw, hc,
                        np.int32(OH), np.int32(OW), np.int32(W), pad=True)

    def run_buf(self, gray_buf, out_buf, H, W, *, wait_for=None):
        v, h, vix, vw, vc, hix, hw, hc = self._axes((H, W))
        OH, OW = v.indices.shape[0], h.indices.shape[0]
        self._dispatch_axes(gray_buf, self._vb(OH, W), out_buf, vix, vw, vc, hix, hw, hc,
                            OH, OW, W, wait_for=wait_for)
        return OH, OW

    def run(self, gray):
        H, W = gray.shape
        v, h, *_ = self._axes((H, W))
        OH, OW = v.indices.shape[0], h.indices.shape[0]
        ob = _rw_buf(self, OH * OW * 2)
        self.run_buf(_ro_host_buf(self, gray), ob, H, W)
        self.q.finish()
        out = np.empty((OH, OW), np.uint16)
        self.cl.enqueue_copy(self.q, out, ob, is_blocking=True)
        return out


class _ExpandDepth(_HalfResample):
    def run_buf(self, depth_buf, src_shape, dst_shape):
        from core.frame_storage import create_transient_frame
        from fusion_methods._openfocus_axes import _axis_plan
        v = _axis_plan(src_shape[0], int(dst_shape[0]), linear=True)
        h = _axis_plan(src_shape[1], int(dst_shape[1]), linear=True)

        def pad(a):
            b = np.zeros((a.shape[0], 8), a.dtype)
            b[:, :a.shape[1]] = a
            return b

        _, W = src_shape
        OH, OW = int(dst_shape[0]), int(dst_shape[1])
        vb = vix = vw = vc = ob = hix = hw = hc = None
        try:
            vb, ob = _rw_buf(self, OH * W * 4), _rw_buf(self, OH * OW * 2)
            vix, vw, vc = _ro_host_buf(self, pad(v.indices)), _ro_host_buf(self, pad(v.weights)), _ro_host_buf(self, v.counts, np.int64)
            hix, hw, hc = _ro_host_buf(self, pad(h.indices)), _ro_host_buf(self, pad(h.weights)), _ro_host_buf(self, h.counts, np.int64)
            self._dispatch_axes(depth_buf, vb, ob, vix, vw, vc, hix, hw, hc, OH, OW, W)
            self.q.finish()
            out = create_transient_frame((OH, OW), np.uint16)
            self.cl.enqueue_copy(self.q, out, ob, is_blocking=True)
            return out
        finally:
            _release_buffers(vb, vix, vw, vc, ob, hix, hw, hc)

    def run(self, depth, shape):
        ib = _ro_host_buf(self, depth)
        try:
            return self.run_buf(ib, depth.shape, shape)
        finally:
            _release_buffers(ib)


class _GpuB:
    """GPU depth_map (half-res + preserve-detail) + MergeWeighted stream."""

    def __init__(self, gpu, img_resize, depth_kernels=None, filter_kernels=None,
                 resample_kernels=None, *, tiled_transpose=True):
        self.gpu, self.img_resize = gpu, img_resize
        cl, ctx, q, mf, pk = gpu.cl, gpu.context, gpu.queue, gpu.cl.mem_flags, gpu.depth_program
        self.cl, self.ctx, self.q, self.mf, self.p = cl, ctx, q, mf, pk
        self.kernels = depth_kernels if depth_kernels is not None else {n: cl.Kernel(pk, n) for n in _DEPTH_KERNEL_NAMES}
        self.filt = _Filter(cl, ctx, q, mf, pk, kernels=filter_kernels, tiled_transpose=tiled_transpose)
        self.half = _HalfResample(cl, ctx, q, mf, pk, kernels=resample_kernels)
        self.expand = _ExpandDepth(cl, ctx, q, mf, pk, kernels=resample_kernels)
        self._cbuf = {}

    def _source_buffer(self, nbytes, slot=0, *, wait_for=None, cancel=None):
        key = f'src_in_{slot}'
        capacity, buf = self._cbuf.get(key, (0, None))
        if buf is None or nbytes > capacity:
            if buf is not None and wait_for:
                for event in wait_for:
                    _wait_event(event, cancel)
            self._cbuf.pop(key, None)
            del buf
            capacity = max(1, nbytes)
            buf = self.cl.Buffer(self.ctx, self.mf.READ_ONLY, capacity)
            self._cbuf[key] = capacity, buf
        return buf

    def _prepare_gray_input(self, frame, cancelled, height, width, half_jpeg=False, *, passthrough=False):
        if half_jpeg:
            from fusion_methods.openfocus_depth import _try_resolve_half_jpeg_gray
            if (half := _try_resolve_half_jpeg_gray(frame, (height // 2, width // 2), cancelled)) is not None:
                return 'half', half, 1, False
        if passthrough:
            from fusion_methods._gpu_ingest_helper import prepare_depth_passthrough_raw
            return prepare_depth_passthrough_raw(frame, height, width, cancelled)
        from fusion_methods._openfocus_pixels import frame_gray_codes
        from core.source_frames import direct_rgb_tiff_gray16, resolve_frame, without_source_cache_growth, without_storing_resolved_frames
        if (self.img_resize is None and not getattr(self.gpu.device_ingest, 'passthrough', False)
                and getattr(frame, 'dtype', None) in (np.uint8, np.uint16)
                and (direct_gray := direct_rgb_tiff_gray16(frame, depth_color=True, should_cancel=cancelled)) is not None):
            if direct_gray.shape != (height, width): raise ValueError("OpenFocus depth requires frames with matching shapes")
            return False, direct_gray, 1, False
        with without_source_cache_growth(), without_storing_resolved_frames():
            pixels = resolve_frame(frame, should_cancel=cancelled)
        if self.img_resize is None:
            if pixels.shape[:2] != (height, width):
                raise ValueError("OpenFocus depth requires frames with matching shapes")
            if pixels.dtype in (np.uint8, np.uint16):
                channels = 1 if pixels.ndim == 2 else int(pixels.shape[2])
                source, bgr_rev = _prepare_gpu_upload(pixels)
                is_u8 = pixels.dtype == np.uint8
                del pixels
                return ('raw_rev' if bgr_rev else True), source, channels, is_u8
        gray = frame_gray_codes(pixels, self.img_resize, cancelled, depth_color=True)
        del pixels
        if gray.shape != (height, width):
            raise ValueError("OpenFocus depth requires frames with matching shapes")
        return False, np.ascontiguousarray(gray, dtype=np.uint16), 1, False

    def _gray_into(self, prepared, gray_buf, height, width, slot=0, *, uploader=None, wait_for=None, cancel=None):
        is_raw, host_buf, channels, is_u8 = prepared
        if is_raw is True or is_raw == 'raw_rev':
            ib = self._source_buffer(host_buf.nbytes, slot=slot, wait_for=wait_for, cancel=cancel)
            if uploader is not None:
                upload = uploader.upload(slot, ib, host_buf, wait_for=wait_for, cancel=cancel)
                wait_upload = _event_wait_list(upload) if uploader.separate_queue else None
            else:
                upload = self.cl.enqueue_copy(self.q, ib, async_upload_view(host_buf), is_blocking=False)
                wait_upload = None
            kern = self.kernels['gray_u8' if is_u8 else 'gray_u16']
            _enqueue_kernel(kern, self.q, (width, height), None, ib, gray_buf, np.int32(height),
                            np.int32(width), np.int32(channels), np.int32(256 if is_u8 else 1),
                            wait_for=wait_upload, pad=True)
            self.gpu.used = True
            return upload, None
        if uploader is not None:
            upload = uploader.upload(slot, gray_buf, host_buf, wait_for=wait_for, cancel=cancel)
            return upload, (_event_wait_list(upload) if uploader.separate_queue else None)
        return self.cl.enqueue_copy(self.q, gray_buf, async_upload_view(host_buf), is_blocking=False), None

    def depth(self, frames, kernel_size, smoothing, feather, shape, count,
              should_cancel, progress_callback=None, *, prefetch=False, live_preview=None,
              preserve_detail: bool = True, half_jpeg: bool = False, half_resolution: bool = True):
        prefetch_slots = getattr(self, '_prefetch_slots', 1 if prefetch else 0)
        ping_pong = bool(getattr(self, '_ping_pong', False))
        from fusion_methods.openfocus_depth import _build_guide_lut, _snap_lut
        from fusion_methods.openfocus_ab import _check_cancel
        cancel, background = lambda: _check_cancel(should_cancel), getattr(self.gpu, 'background', None)
        height, width = int(shape[0]), int(shape[1])
        preserve_detail, half_jpeg = preserve_detail and half_resolution, half_jpeg and half_resolution
        oh, ow = (height // 2, width // 2) if half_resolution else (height, width)
        m, m_bytes = oh * ow, oh * ow * 2
        radius = max(1, int(kernel_size or 17) // 2)
        parameter = float(np.float64(radius) * np.float64(np.float32(0.075)))
        extent = np.float32(max(oh, ow))
        fine_r = float(np.float32(extent * np.float32(parameter * 0.5) / np.float32(100)))
        coarse_r = float(np.float32(extent * np.float32(parameter * 2.0) / np.float32(100)))
        smooth = np.float32(np.float32(smoothing) * np.float32(0.75) * np.float32(0.03125))
        scale = float(np.float32(extent * smooth / np.float32(100)))
        low = float(np.float32(extent * np.float32(smooth * np.float32(64)) / np.float32(100)))
        step = 65535 // (count - 1)

        completed, prepared_iter, reader, uploader, allocated = False, None, None, None, []
        try:
            cancel()

            def _alloc(nbytes):
                buf = _rw_buf(self, nbytes)
                allocated.append(buf)
                return buf

            gray_bufs = tuple(_alloc(height * width * 2) for _ in range(2 if ping_pong else 1))
            pb = _alloc(m_bytes) if (preserve_detail or scale != 0.0) else None
            sb = _alloc(m_bytes) if (preserve_detail or scale != 0.0) else None
            d_best_buf, d_second_buf, d_winner_buf = (
                (_alloc(m_bytes), _alloc(m_bytes), _alloc(m_bytes)) if preserve_detail else (None, None, None)
            )
            half_buf, fine_buf, act_raw_buf, act_buf, best_buf, depth_buf, votes_buf = (
                _alloc(m_bytes) for _ in range(7)
            )
            from fusion_methods._gpu_ingest_helper import depth_passthrough_ingest
            stream_ingest = depth_passthrough_ingest(self.gpu.device_ingest, frames, self.img_resize, height, width, half_jpeg=half_jpeg)
            use_pt = stream_ingest is not None and not getattr(stream_ingest, 'is_streaming', False)
            stream_ch = 1 if frames[0].ndim == 2 else int(frames[0].shape[2])
            fused_gray = (stream_ingest is not None and getattr(stream_ingest, 'interpolation', None) == 'lanczos'
                          and all(getattr(f, 'dtype', None) in (np.uint8, np.uint16) for f in frames))
            dev_work = _alloc(m * 4 if half_jpeg else height * width * stream_ch * 4) if (stream_ingest is not None and not fused_gray) else None
            dev_codes = _alloc(height * width * stream_ch * 2) if (stream_ingest is not None and not half_jpeg and not fused_gray) else None
            max_upload = int(getattr(self, '_max_upload_bytes', height * width * 2))
            decode_item_bytes = int(getattr(self, '_decode_item_bytes', max_upload))
            if ping_pong:
                uploader = _PinnedUploader(self.cl, self.ctx, self.q, getattr(self.gpu, 'transfer_queue', None), 2, max_upload)
            if live_preview is not None:
                reader = _PreviewPlaneReader(self.cl, self.ctx, self.q, self.kernels['sample_focus_plane'], (oh, ow), np.uint16)
            prepared_iter = _frame_prefetch._iter_prefetched(
                frames, lambda _i, f, c: self._prepare_gray_input(f, c, height, width, half_jpeg, passthrough=use_pt),
                enabled=prefetch, should_cancel=should_cancel,
                max_in_flight=max(1, max(1, int(prefetch_slots)) if prefetch else 0),
                item_bytes=decode_item_bytes,
            )
            detail_tmp_buf = self.half._vb(oh, width) if preserve_detail else None
            use_sep_smooth = preserve_detail and 'detail_smooth_h' in self.kernels and 'detail_smooth_v' in self.kernels
            ring = _SlotRing(self.cl, self.q, gray_bufs, ping_pong, uploader, cancel)

            for idx, prepared in prepared_iter:
                slot = idx & 1 if ping_pong else 0
                prev_slot_ev = ring.events[slot]
                if prev_slot_ev is not None and (uploader is None or not uploader.separate_queue):
                    ring.wait_slot(slot)
                    prev_slot_ev = None
                cancel()
                gray_buf = gray_bufs[slot]
                if stream_ingest is not None:
                    from fusion_methods._gpu_ingest_helper import stream_depth_ingest
                    upload, wait_upload = stream_depth_ingest(
                        self, stream_ingest, prepared, gray_buf, dev_work, dev_codes, idx, height, width, oh, ow,
                        slot=slot, uploader=uploader, wait_for=_event_wait_list(prev_slot_ev), cancel=cancel)
                else:
                    upload, wait_upload = self._gray_into(
                        prepared, gray_buf, height, width, slot=slot,
                        uploader=uploader, wait_for=_event_wait_list(prev_slot_ev), cancel=cancel,
                    )
                cancel()
                if prepared[0] == 'half' or not half_resolution:
                    self.gpu.used = True
                    self.filt.run_buf(gray_buf, fine_buf, oh, ow, fine_r, wait_for=wait_upload)
                    cancel()
                    _enqueue_kernel(self.kernels['activity'], self.q, (m,), None, gray_buf, fine_buf, act_raw_buf, np.int32(m), pad=True)
                else:
                    if preserve_detail:
                        _enqueue_kernel(self.kernels['detail_pool'], self.q, (ow, oh), None, gray_buf, pb, np.int32(height), np.int32(width), np.int32(oh), np.int32(ow), wait_for=wait_upload, pad=True)
                        wait_upload = None
                        if use_sep_smooth:
                            _enqueue_kernel(self.kernels['detail_smooth_h'], self.q, (ow, oh), None, pb, detail_tmp_buf, np.int32(oh), np.int32(ow), pad=True)
                            _enqueue_kernel(self.kernels['detail_smooth_v'], self.q, (ow, oh), None, detail_tmp_buf, sb, np.int32(oh), np.int32(ow), pad=True)
                        else:
                            _enqueue_kernel(self.kernels['detail_smooth'], self.q, (ow, oh), None, pb, sb, np.int32(oh), np.int32(ow), pad=True)
                    self.gpu.used = True
                    cancel()
                    self.half.run_buf(gray_buf, half_buf, height, width, wait_for=wait_upload)
                    cancel()
                    self.filt.run_buf(half_buf, fine_buf, oh, ow, fine_r)
                    cancel()
                    _enqueue_kernel(self.kernels['activity'], self.q, (m,), None, half_buf, fine_buf, act_raw_buf, np.int32(m), pad=True)
                if background is not None: background.read(self.cl, self.q, gray_buf if prepared[0] == 'half' or not half_resolution else half_buf, idx)
                self.filt.run_buf(act_raw_buf, act_buf, oh, ow, coarse_r)
                code = idx * step
                if idx == 0:
                    self.cl.enqueue_copy(self.q, best_buf, act_buf)
                    last_event = _enqueue_kernel(self.kernels['init_activity'], self.q, (m,), None, act_buf, depth_buf, votes_buf, np.uint32(count), np.int32(m), pad=True)
                    if preserve_detail:
                        self.cl.enqueue_copy(self.q, d_best_buf, sb)
                        last_event = _enqueue_kernel(self.kernels['init_detail'], self.q, (m,), None, d_second_buf, d_winner_buf, np.int32(m), pad=True)
                else:
                    last_event = _enqueue_kernel(self.kernels['select_activity'], self.q, (m,), None, act_buf, best_buf, depth_buf, votes_buf, np.uint16(code), np.uint32(count), np.int32(m), pad=True)
                    if preserve_detail:
                        last_event = _enqueue_kernel(self.kernels['detail_select'], self.q, (m,), None, sb, d_best_buf, d_second_buf, d_winner_buf, np.uint16(code), np.int32(m), pad=True)
                deferred = ring.end(slot, last_event, (prepared, upload), keep_pinned_only=True)
                if reader is not None and live_preview.ready():
                    ring.wait_slot(slot) if deferred else cancel()
                    sample = reader.read(depth_buf, live_preview)
                    if sample is not None:
                        live_preview.show_positions(sample, idx, count, step * (count - 1), sampled=True)
                del upload, prepared
                if progress_callback is not None:
                    progress_callback(idx, count)

            ring.finish_pass()
            if uploader is not None:
                uploader.close()
                uploader = None
            cancel()
            if preserve_detail:
                self.kernels['detail_confidence'](self.q, (m,), None, best_buf, d_best_buf, d_second_buf, np.int32(m))
            if scale != 0.0:
                if 'zero_u32' in self.kernels and 'confidence_hist' in self.kernels:
                    hist_buf = _alloc(65536 * 4)
                    self.kernels['zero_u32'](self.q, (65536,), None, hist_buf, np.int32(65536))
                    self.kernels['confidence_hist'](self.q, (m,), None, best_buf, votes_buf, hist_buf, np.int32(m))
                    hist_u32 = np.empty(65536, dtype=np.uint32)
                    self.cl.enqueue_copy(self.q, hist_u32, hist_buf, is_blocking=True)
                    hist = hist_u32.astype(np.int64, copy=False)
                else:
                    self.kernels['confidence'](self.q, (m,), None, best_buf, votes_buf, np.int32(m))
                    best = np.empty((oh, ow), dtype=np.uint16)
                    self.cl.enqueue_copy(self.q, best, best_buf, is_blocking=True)
                    hist = np.bincount(best.ravel(), minlength=65536)
                lut = _build_guide_lut(hist, m)
                lb = _ro_host_buf(self, lut)
                allocated.append(lb)
                self.kernels['guide'](self.q, (m,), None, best_buf, lb, pb, np.int32(m))
                for _ in range(2):
                    cancel()
                    self.filt.axis_guided_buf(depth_buf, pb, sb, oh, ow, scale, low, axis=1)
                    cancel()
                    self.filt.axis_guided_buf(sb, pb, depth_buf, oh, ow, scale, low, axis=0)
            if step >> 1:
                sb_lut = _ro_host_buf(self, _snap_lut(feather).astype(np.int64))
                allocated.append(sb_lut)
                self.kernels['snap'](self.q, (m,), None, depth_buf, sb_lut, np.int32(step), np.int32(m))
            if preserve_detail:
                self.kernels['apply_detail'](self.q, (m,), None, depth_buf, d_second_buf, d_winner_buf, np.int32(m))
            cancel()
            out = self.expand.run_buf(depth_buf, (oh, ow), shape) if half_resolution else np.empty(shape, dtype=np.uint16)
            if not half_resolution:
                self.cl.enqueue_copy(self.q, out, depth_buf, is_blocking=True)
            completed = True
            return out
        finally:
            if not completed:
                self.gpu._drain_queue()
            for obj in (uploader, prepared_iter, reader):
                if obj is not None:
                    obj.close()
            caches = (self._cbuf, self.filt._bufs, self.half._cache, self.half._scratch,
                      self.expand._cache, self.expand._scratch)
            _release_buffers(allocated, *caches)
            for cache in caches:
                cache.clear()
