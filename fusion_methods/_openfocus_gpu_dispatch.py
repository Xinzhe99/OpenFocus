"""OpenCL workgroup sizing for bounds-checked kernels.

When an auto-cropped image dimension is prime or not divisible by 8/16/32,
OpenCL drivers with ``local_size=None`` fall back to tiny workgroups (down to
1-2 work-items along X), losing 10x-35x GPU throughput. Rounding up to warp-
friendly workgroup multiples preserves exact execution for bounds-checked
kernels while guaranteeing coalesced full-warp occupancy.
"""
from __future__ import annotations

from utils.logging_setup import get_logger

_LOG = get_logger(__name__)

_KERNEL_WG_CACHE: dict[tuple[int, int], int] = {}


def _kernel_max_wg(kernel, device) -> int:
    key = (id(kernel), id(device))
    cached = _KERNEL_WG_CACHE.get(key)
    if cached is not None:
        return cached
    max_wg = getattr(device, 'max_work_group_size', None)
    if not isinstance(max_wg, int) or max_wg < 1:
        return 0
    try:
        import pyopencl as cl
        kwg = int(kernel.get_work_group_info(cl.kernel_work_group_info.WORK_GROUP_SIZE, device))
        if kwg > 0:
            max_wg = min(max_wg, kwg)
    except Exception:
        _LOG.debug('kernel workgroup size probe failed; keeping device limit', exc_info=True)
    if len(_KERNEL_WG_CACHE) > 256:
        _KERNEL_WG_CACHE.clear()
    _KERNEL_WG_CACHE[key] = max_wg
    return max_wg


def _floor_pow2(value: int) -> int:
    return 1 << (value.bit_length() - 1) if value > 0 else 0


def padded_work_size(kernel, queue, gsize: tuple[int, ...]):
    """Return ``(padded_global, local)`` for bounds-checked kernels."""
    device = getattr(queue, 'device', None)
    max_items = getattr(device, 'max_work_item_sizes', None)
    if device is None or not max_items:
        return gsize, None
    max_wg = _kernel_max_wg(kernel, device)
    if max_wg < 64:
        return gsize, None
    ndim = len(gsize)
    if ndim == 1:
        n = int(gsize[0])
        if n <= 1:
            return gsize, None
        lx = _floor_pow2(min(256, max_wg, int(max_items[0])))
        return ((((n + lx - 1) // lx) * lx,), (lx,)) if lx >= 32 else (gsize, None)
    if ndim == 2:
        gx, gy = int(gsize[0]), int(gsize[1])
        if gx <= 1 and gy <= 1:
            return gsize, None
        if gx == 1:
            ly = _floor_pow2(min(64, max_wg, int(max_items[1])))
            return (1, ((gy + ly - 1) // ly) * ly), (1, ly)
        if gy == 1:
            lx = _floor_pow2(min(64, max_wg, int(max_items[0])))
            return (((gx + lx - 1) // lx) * lx, 1), (lx, 1)
        lx = _floor_pow2(min(32, max_wg, int(max_items[0])))
        ly = _floor_pow2(min(8, max(1, max_wg // max(1, lx)), int(max_items[1])))
        if lx * ly < 16:
            return gsize, None
        return (((gx + lx - 1) // lx) * lx, ((gy + ly - 1) // ly) * ly), (lx, ly)
    return gsize, None


def half_jpeg_depth_eligible(frames, img_resize, preserve_detail: bool) -> bool:
    """Whether OpenFocus B GPU depth may decode 1/2-DCT JPEG luma directly."""
    if preserve_detail or img_resize is not None or not frames:
        return False
    from fusion_methods.openfocus_depth import _half_jpeg_pass_eligible
    return all(_half_jpeg_pass_eligible(frame) for frame in frames)


def gf_prepare_run(gpu, frames, height, width, img_resize, label, should_cancel, progress_callback,
                   need_fn, largest_fn):
    """Compute GF/GFG staging, admit workspace & ping-pong, and emit initial progress."""
    import numpy as np
    from fusion_methods import _openfocus_gpu as _ogpu
    from fusion_methods import _openfocus_gpu_base as _base
    from fusion_methods.openfocus_ab import _check_cancel
    from utils.image_utils import fuse_output_dtype

    shape, n, count = (height, width, 3), height * width, len(frames)
    total_steps = count * 2
    if progress_callback is not None:
        progress_callback(0, total_steps)
    _check_cancel(should_cancel)
    out_dtype = fuse_output_dtype(frames)
    is_u8_out = out_dtype == np.uint8
    out_itemsize = 1 if is_u8_out else 4
    out_bytes = n * 3 * out_itemsize
    readback_bytes = min(max(3 * out_itemsize, out_bytes), _base._READBACK_BUFFER_BYTES)
    snapshot, host_budget, source_peak, src_bytes, staging = _ogpu._gf_host_staging(
        frames, shape, img_resize, out_bytes, readback_bytes, label, should_cancel,
    )
    need = need_fn(n, src_bytes, readback_bytes)
    limit, _ = _base._admit_workspace(gpu.device, snapshot, host_budget, staging, need,
                                      largest_fn(n, src_bytes, readback_bytes), label)
    _, prefetch_slots, ping_pong = _base._compute_ping_pong(
        gpu.device, count, need, src_bytes, limit, host_budget, staging, source_peak,
    )
    return (shape, n, count, total_steps, out_dtype, is_u8_out, out_itemsize,
            readback_bytes, src_bytes, prefetch_slots, ping_pong)


def gf_readback_output(gpu, shape, n, out_dtype, out_itemsize, readback_bytes,
                       kern, run_fn, acc_buf, should_cancel, progress_callback, total_steps):
    """Read back normalized GF/GFG output in bounded chunks and finalize progress."""
    import numpy as np
    from fusion_methods._openfocus_gpu_base import _readback_chunks, _release_buffers
    from fusion_methods.openfocus_ab import _check_cancel

    _check_cancel(should_cancel)
    out = np.empty(shape, dtype=out_dtype)
    dst_buf = gpu.cl.Buffer(gpu.ctx, gpu.mf.WRITE_ONLY, readback_bytes)
    try:
        chunk_pixels = max(1, readback_bytes // (3 * out_itemsize))
        _readback_chunks(gpu.cl, gpu.q, dst_buf, out.reshape(n, 3), n, chunk_pixels,
                         kern, run_fn, acc_buf, should_cancel)
    finally:
        _release_buffers(dst_buf)
    if progress_callback is not None:
        progress_callback(total_steps, total_steps)
    _check_cancel(should_cancel)
    return out
