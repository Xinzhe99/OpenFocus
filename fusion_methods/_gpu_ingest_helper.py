"""Shared GPU device-ingest passthrough helpers for classical OpenCL fusion methods.

Allows Guided Filter (GFF), GFG-FGF, DCT, and DTCWT to decode raw unwarped
SourceFrame pixels once per pass, upload them directly, and run GPU-resident
Lanczos4 warp + exposure gain via ``GpuPostChain`` without host-side deferred
warp round-trips or ``frame_resolution_cache`` spill thrashing.
"""
from __future__ import annotations

from typing import NamedTuple

import numpy as np


class PreparedUpload(NamedTuple):
    host_src: np.ndarray
    channels: int
    kind: str
    bgr_rev: int

    @property
    def is_reversed_rgb(self) -> bool:
        return bool(self.bgr_rev)


class PreparedDepthUpload(NamedTuple):
    tag: object
    host_buf: np.ndarray
    channels: int
    is_u8: bool

    @property
    def is_reversed_rgb(self) -> bool:
        return self.tag == 'raw_rev'


def require_streaming_device_path(device_ingest, active: bool, label: str) -> None:
    """Raise ``GpuError`` when a streaming ingest cannot run on its GPU device path."""
    if not active and getattr(device_ingest, 'is_streaming', False):
        from fusion_methods._openfocus_gpu_base import GpuError
        raise GpuError(f'{label} streaming device ingest requires GPU device path')


def ingest_passthrough_active(device_ingest, frames, img_resize, height: int, width: int) -> bool:
    """True when ``device_ingest`` can run GPU-resident raw warp+exposure."""
    active = False
    if (device_ingest is not None and device_ingest.chain is not None
            and getattr(device_ingest, 'passthrough', False)
            and img_resize is None and frames):
        if (device_ingest.dst_shape(height, width) == (height, width)
                and all(getattr(f, 'dtype', None) in (np.uint8, np.uint16) for f in frames)):
            active = True
    require_streaming_device_path(device_ingest, active, 'GPU')
    return active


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
    from core.source_frames import without_source_cache_growth, without_storing_resolved_frames
    from fusion_methods._openfocus_gpu_base import _prepare_gpu_upload
    from fusion_methods.openfocus_ab import _check_cancel

    _check_cancel(cancelled)
    with without_source_cache_growth(), without_storing_resolved_frames():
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
    return PreparedUpload(host_src, channels, kind, 1 if bgr_rev else 0)


def run_device_ingest(device_ingest, queue, raw_buf, work_buf, code_buf,
                      host_src, index: int, height: int, width: int, channels: int,
                      bgr_rev: int, *, wait_for=None):
    """Warp + exposure-scale ``raw_buf`` on GPU and pack into ``code_buf``.

    Returns ``(code_buf, kind, new_bgr_rev)`` where ``new_bgr_rev == 0`` because
    ``pack_to_codes`` already swaps reversed BGR views into contiguous order.
    """
    from fusion_methods._openfocus_gpu_post import _is_identity_matrix

    chain = device_ingest.chain
    up_h, up_w = int(host_src.shape[0]), int(host_src.shape[1])
    is_u8 = host_src.dtype == np.uint8
    out_dtype = np.uint8 if is_u8 else np.uint16
    mat = device_ingest.matrix(index)
    gain = device_ingest.gain(index)
    chain.note_frame_upload()
    if up_h == int(height) and up_w == int(width) and _is_identity_matrix(mat):
        chain.pack_identity_to_codes(
            queue, raw_buf, code_buf, pixels=int(height) * int(width),
            channels=channels, dtype=out_dtype, gain=gain, reverse=bool(bgr_rev),
            wait_for=wait_for,
        )
        return code_buf, ('u8' if is_u8 else 'u16'), 0
    chain.ingest_to_device_buffer(
        queue, raw_buf, work_buf,
        src_shape=(up_h, up_w, channels), dst_shape=(height, width),
        src_dtype=host_src.dtype, matrix=mat,
        gain=gain,
        interpolation=device_ingest.interpolation, reverse_gain=bool(bgr_rev),
        border_replicate=bool(getattr(device_ingest, 'border_replicate', False)), wait_for=wait_for,
    )
    chain.pack_to_codes(
        queue, work_buf, code_buf, pixels=int(height) * int(width),
        channels=channels, dtype=out_dtype, reverse=bool(bgr_rev),
    )
    return code_buf, ('u8' if is_u8 else 'u16'), 0


def depth_passthrough_ingest(device_ingest, frames, img_resize, height: int, width: int, *, half_jpeg: bool = False):
    """Return ``device_ingest`` when OpenFocus B Pass 1 depth can warp+expose raw frames on GPU."""
    if device_ingest is None or device_ingest.chain is None:
        return None
    if getattr(device_ingest, 'is_streaming', False):
        return device_ingest
    if (not half_jpeg and getattr(device_ingest, 'passthrough', False) and img_resize is None and frames
            and device_ingest.dst_shape(height, width) == (height, width)
            and all(getattr(f, 'dtype', None) in (np.uint8, np.uint16) for f in frames)):
        return device_ingest
    return None


def prepare_depth_passthrough_raw(frame, height: int, width: int, cancelled):
    """Resolve raw unwarped pixels for OpenFocus B Pass 1 GPU-resident Lanczos4 depth."""
    from core._device_ingest_handoff import raw_source_pixels
    from core.source_frames import without_source_cache_growth, without_storing_resolved_frames
    from fusion_methods._openfocus_gpu_base import _prepare_gpu_upload

    with without_source_cache_growth(), without_storing_resolved_frames():
        pixels = raw_source_pixels(frame, should_cancel=cancelled)
    if pixels.shape[0] < height or pixels.shape[1] < width:
        raise ValueError("OpenFocus depth passthrough needs full raw frames")
    channels = 1 if pixels.ndim == 2 else int(pixels.shape[2])
    source, bgr_rev = _prepare_gpu_upload(pixels)
    is_u8 = pixels.dtype == np.uint8
    del pixels
    return PreparedDepthUpload('raw_rev' if bgr_rev else True, source, channels, is_u8)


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
    border_rep = bool(getattr(stream_ingest, 'border_replicate', False))
    if tag == 'half':
        sh, sw = int(host_buf.shape[0]), int(host_buf.shape[1])
        half_mat = np.diag([sw / float(width), sh / float(height), 1.0]) @ mat @ np.diag([width / float(ow), height / float(oh), 1.0])
        luma_gain = (float(sum(gain) / len(gain)) if isinstance(gain, (tuple, list)) else gain)
        if stream_ingest.interpolation == 'lanczos':
            from fusion_methods._openfocus_gpu_lanczos import run_lanczos_depth_gray
            if run_lanczos_depth_gray(
                chain, gpu_b.q, ib, gray_buf, src_shape=(sh, sw, 1), dst_shape=(oh, ow),
                src_dtype=np.uint16, matrix=half_mat, gain=luma_gain, scale=1,
                border_replicate=border_rep, wait_for=wait_upload,
            ) is not None:
                gpu_b.gpu.used = True
                return upload, None
        chain.ingest_to_device_buffer(
            gpu_b.q, ib, dev_work, src_shape=(sh, sw, 1), dst_shape=(oh, ow),
            src_dtype=np.uint16, matrix=half_mat, gain=luma_gain,
            interpolation=stream_ingest.interpolation, border_replicate=border_rep, wait_for=wait_upload,
        )
        chain.pack_to_codes(gpu_b.q, dev_work, gray_buf, pixels=oh * ow, channels=1, dtype=np.uint16, reverse=False)
        gpu_b.gpu.used = True
        return upload, None

    src_h, src_w = int(host_buf.shape[0]), int(host_buf.shape[1])
    src_dtype = np.uint8 if is_u8 else np.uint16
    bgr_rev = prepared.is_reversed_rgb if isinstance(prepared, PreparedDepthUpload) else (tag == 'raw_rev')
    if stream_ingest.interpolation == 'lanczos' and mat is not None:
        from fusion_methods._openfocus_gpu_lanczos import run_lanczos_depth_gray
        if run_lanczos_depth_gray(
            chain, gpu_b.q, ib, gray_buf, src_shape=(src_h, src_w, channels), dst_shape=(height, width),
            src_dtype=src_dtype, matrix=mat, gain=gain, scale=256 if is_u8 else 1,
            reverse=bgr_rev, border_replicate=border_rep, wait_for=wait_upload,
        ) is not None:
            gpu_b.gpu.used = True
            return upload, None
    chain.ingest_to_device_buffer(
        gpu_b.q, ib, dev_work, src_shape=(src_h, src_w, channels), dst_shape=(height, width),
        src_dtype=src_dtype, matrix=mat, gain=gain,
        interpolation=stream_ingest.interpolation, reverse_gain=bgr_rev,
        border_replicate=border_rep, wait_for=wait_upload,
    )
    chain.pack_to_codes(gpu_b.q, dev_work, dev_codes, pixels=height * width, channels=channels, dtype=src_dtype, reverse=False)
    kern = gpu_b.kernels['gray_u8' if is_u8 else 'gray_u16']
    _enqueue_kernel(kern, gpu_b.q, (width, height), None, dev_codes, gray_buf,
                    np.int32(height), np.int32(width), np.int32(channels),
                    np.int32(256 if is_u8 else 1), pad=True)
    gpu_b.gpu.used = True
    return upload, None
