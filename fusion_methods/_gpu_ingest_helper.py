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
