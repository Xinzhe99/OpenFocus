"""OpenCL workgroup sizing for bounds-checked kernels.

When an auto-cropped image dimension is prime or not divisible by 8/16/32,
OpenCL drivers with ``local_size=None`` fall back to tiny workgroups (down to
1-2 work-items along X), losing 10x-35x GPU throughput. Rounding up to warp-
friendly workgroup multiples preserves exact execution for bounds-checked
kernels while guaranteeing coalesced full-warp occupancy.
"""
from __future__ import annotations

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
        pass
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
