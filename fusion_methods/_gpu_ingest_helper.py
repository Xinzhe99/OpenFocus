"""Shared GPU device-ingest passthrough helpers for classical OpenCL fusion methods.

Allows Guided Filter (GFF), GFG-FGF, DCT, and DTCWT to decode raw unwarped
SourceFrame pixels once per pass, upload them directly, and run GPU-resident
Lanczos4 warp + exposure gain via ``GpuPostChain`` without host-side deferred
warp round-trips or ``frame_resolution_cache`` spill thrashing.
"""
from __future__ import annotations

import numpy as np


def ingest_passthrough_active(device_ingest, frames, img_resize, height: int, width: int) -> bool:
    """True when ``device_ingest`` can run GPU-resident raw warp+exposure."""
    if (device_ingest is None or device_ingest.chain is None
            or not getattr(device_ingest, 'passthrough', False)
            or img_resize is not None or not frames):
        return False
    from core.precision import is_fast
    if not is_fast():
        return False
    if device_ingest.dst_shape(height, width) != (height, width):
        return False
    return all(getattr(f, 'dtype', None) in (np.uint8, np.uint16) for f in frames)


def ingest_workspace_bytes(height: int, width: int, channels: int, *, is_u8: bool) -> tuple[int, int, int]:
    """Return ``(work_f32_bytes, codes_bytes, max_single_alloc)`` for device ingest."""
    pixels = int(height) * int(width)
    work_bytes = pixels * int(channels) * 4
    code_bytes = pixels * int(channels) * (1 if is_u8 else 2)
    return work_bytes, code_bytes, max(work_bytes, code_bytes)


def ingest_raw_upload_bytes(frames) -> tuple[int, int]:
    """Return ``(max_raw_src_bytes, max_host_staging_bytes)`` across ``frames``."""
    from core._device_ingest_handoff import passthrough_source_bytes, raw_source_shape
    max_raw = max_peak = 0
    for frame in frames:
        raw_shape = raw_source_shape(frame)
        itemsize = int(np.dtype(frame.dtype).itemsize)
        channels = 1 if frame.ndim == 2 else int(frame.shape[2])
        raw_nbytes = (int(raw_shape[0]) * int(raw_shape[1]) * channels * itemsize
                      if raw_shape is not None else int(frame.nbytes))
        max_raw = max(max_raw, raw_nbytes, int(frame.nbytes))
        max_peak = max(max_peak, int(passthrough_source_bytes(frame)))
    return max_raw, max_peak


def prepare_raw_ingest_upload(source, height: int, width: int, label: str, cancelled):
    """Resolve raw unwarped pixels for GPU-side Lanczos4 warp + exposure gain."""
    from core._device_ingest_handoff import raw_source_pixels
    from core.source_frames import without_source_cache_growth
    from fusion_methods._openfocus_gpu_base import _prepare_gpu_upload
    from fusion_methods.openfocus_ab import _check_cancel

    _check_cancel(cancelled)
    with without_source_cache_growth():
        raw = raw_source_pixels(source, should_cancel=cancelled)
    _check_cancel(cancelled)
    if raw.dtype not in (np.uint8, np.uint16):
        raise ValueError(f'{label} GPU passthrough requires uint8 or uint16 input, got {raw.dtype}')
    channels = 1 if raw.ndim == 2 else int(raw.shape[2])
    if channels not in (1, 3, 4):
        raise ValueError(f'{label} requires 1, 3, or 4 channels, got {channels}')
    host_src, bgr_rev = _prepare_gpu_upload(raw, raw.dtype)
    del raw
    kind = 'u8' if host_src.dtype == np.uint8 else 'u16'
    return host_src, channels, kind, (1 if bgr_rev else 0)


def run_device_ingest(device_ingest, queue, raw_buf, work_buf, code_buf,
                      host_src, index: int, height: int, width: int, channels: int,
                      bgr_rev: int, *, wait_for=None):
    """Warp + exposure-scale ``raw_buf`` on GPU and pack into ``code_buf``.

    Returns ``(code_buf, kind, new_bgr_rev)`` where ``new_bgr_rev == 0`` because
    ``pack_to_codes`` already swaps reversed BGR views into contiguous order.
    """
    chain = device_ingest.chain
    up_h, up_w = int(host_src.shape[0]), int(host_src.shape[1])
    is_u8 = host_src.dtype == np.uint8
    chain.note_frame_upload()
    chain.ingest_to_device_buffer(
        queue, raw_buf, work_buf,
        src_shape=(up_h, up_w, channels), dst_shape=(height, width),
        src_dtype=host_src.dtype, matrix=device_ingest.matrix(index),
        gain=device_ingest.gain(index),
        interpolation=device_ingest.interpolation, wait_for=wait_for,
    )
    out_dtype = np.uint8 if is_u8 else np.uint16
    chain.pack_to_codes(
        queue, work_buf, code_buf, pixels=int(height) * int(width),
        channels=channels, dtype=out_dtype, reverse=bool(bgr_rev),
    )
    return code_buf, ('u8' if is_u8 else 'u16'), 0


def stream_depth_ingest(gpu_b, stream_ingest, prepared, gray_buf, dev_work, dev_codes,
                        idx: int, height: int, width: int, oh: int, ow: int,
                        *, slot: int, uploader, wait_for, cancel):
    """Upload one raw frame for OpenFocus B Pass 1 and warp+expose it on GPU."""
    from fusion_methods._openfocus_gpu_base import _enqueue_kernel, _event_wait_list, async_upload_view

    tag, host_buf, channels, is_u8 = prepared
    ib = gpu_b._source_buffer(host_buf.nbytes, slot=slot, wait_for=wait_for, cancel=cancel)
    if uploader is not None:
        upload = uploader.upload(slot, ib, host_buf, wait_for=wait_for, cancel=cancel)
        wait_upload = _event_wait_list(upload) if uploader.separate_queue else None
    else:
        upload = gpu_b.cl.enqueue_copy(gpu_b.q, ib, async_upload_view(host_buf), is_blocking=False)
        wait_upload = None

    mat = stream_ingest.matrix(idx)
    gain = stream_ingest.gain(idx)
    chain = stream_ingest.chain
    if tag == 'half':
        sh, sw = int(host_buf.shape[0]), int(host_buf.shape[1])
        half_mat = np.diag([sw / float(width), sh / float(height), 1.0]) @ mat @ np.diag([width / float(ow), height / float(oh), 1.0])
        luma_gain = (float(sum(gain) / len(gain)) if isinstance(gain, (tuple, list)) else gain)
        chain.ingest_to_device_buffer(
            gpu_b.q, ib, dev_work, src_shape=(sh, sw, 1), dst_shape=(oh, ow),
            src_dtype=np.uint16, matrix=half_mat, gain=luma_gain,
            interpolation=stream_ingest.interpolation, wait_for=wait_upload,
        )
        chain.pack_to_codes(gpu_b.q, dev_work, gray_buf, pixels=oh * ow, channels=1, dtype=np.uint16, reverse=False)
        gpu_b.gpu.used = True
        return upload, None

    src_h, src_w = int(host_buf.shape[0]), int(host_buf.shape[1])
    src_dtype = np.uint8 if is_u8 else np.uint16
    chain.ingest_to_device_buffer(
        gpu_b.q, ib, dev_work, src_shape=(src_h, src_w, channels), dst_shape=(height, width),
        src_dtype=src_dtype, matrix=mat, gain=gain,
        interpolation=stream_ingest.interpolation, wait_for=wait_upload,
    )
    chain.pack_to_codes(gpu_b.q, dev_work, dev_codes, pixels=height * width, channels=channels, dtype=src_dtype, reverse=False)
    kern = gpu_b.kernels['gray_u8' if is_u8 else 'gray_u16']
    _enqueue_kernel(kern, gpu_b.q, (width, height), None, dev_codes, gray_buf,
                    np.int32(height), np.int32(width), np.int32(channels),
                    np.int32(256 if is_u8 else 1), pad=True)
    gpu_b.gpu.used = True
    return upload, None
