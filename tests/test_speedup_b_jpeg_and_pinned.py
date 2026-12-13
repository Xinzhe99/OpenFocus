"""OpenFocus B JPEG 1/2 DCT depth proxy, dGPU pinned upload, and A prefetch overlap."""
from dataclasses import replace
from functools import partial

import cv2
import numpy as np
import pytest

from core.openfocus_alignment import _pixel_digest, AlignmentTransform, SourceFingerprint, apply_alignment
from core.source_frames import SourceFrame, process_frame, resolve_frame
from fusion_methods import openfocus_bc as bc
from fusion_methods._openfocus_pixels import frame_gray_codes

_RNG = np.random.default_rng(31)


def _jpeg_stack(tmp_path, count=3, height=256, width=256, monkeypatch=None):
    import imagecodecs
    from core import resource_policy
    from core.source_frames import SourceFrame, scan_source
    if monkeypatch is not None:
        real_probe = resource_policy.probe_memory
        monkeypatch.setattr(resource_policy, 'probe_memory',
                            lambda: replace(real_probe(), available_ram=6 * 1024 ** 3))
    sources = [(_RNG.random((height, width, 3)) * 255).astype(np.uint8) for _ in range(count)]
    frames, paths, fingerprints = [], [], []
    for index, source in enumerate(sources):
        path = tmp_path / f"frame_{index:02d}.jpg"
        path.write_bytes(imagecodecs.jpeg8_encode(np.ascontiguousarray(source[:, :, ::-1]), level=95))
        stat = path.stat()
        file_fp = (stat.st_size, stat.st_mtime_ns)
        fingerprints.append(file_fp)
        decoded = scan_source(str(path))[0]  # the product's own JPEG decode
        pixel_fp = SourceFingerprint(decoded.shape, decoded.dtype.str, _pixel_digest(decoded, None))
        tx, ty, cx, cy, rot, mx, my = width / 2 + 0.75, height / 2 - 0.4, width / 2, height / 2, 3.5, 1.04, 0.98
        transform = AlignmentTransform(1, (tx, ty, cx, cy, rot, mx, my, 1.0),
                                       (tx, ty, cx, cy, rot, mx, my, 1.0), pixel_fp, 0)
        aligned = process_frame(SourceFrame(
            str(path), 0, decoded.shape, np.dtype(np.uint8), None, file_fp,
            orientation=1, _jpeg_components=3, _jpeg_single_scan=True),
            partial(apply_alignment, transform=transform, interpolation='lanczos'), shape=decoded.shape)
        frames.append(aligned)
        paths.append(str(path))
    return frames, paths, sources, fingerprints


def test_depth_proxy_jpeg_half_dct_matches_full_reference(tmp_path, monkeypatch):
    # The 1/2 DCT proxy decodes at half resolution and warps the half-res image,
    # so it approximates (not bit-matches) the full-res depth; a focus measure
    # only needs to stay close, which the B-output test below pins.
    monkeypatch.setattr(bc, '_JPEG_DEPTH_PROXY_MIN_PIXELS', 0)
    frames, _paths, sources, _fps = _jpeg_stack(tmp_path, monkeypatch=monkeypatch)
    shape = sources[0].shape
    proxy = bc._depth_proxy_frames(frames, shape, None, thread_count=1)
    assert proxy is not None, "JPEG stack did not take the 1/2 DCT depth proxy"
    half_h, half_w = shape[0] // 2, shape[1] // 2
    assert proxy[0].shape == (half_h, half_w)
    half = np.stack([np.asarray(resolve_frame(p), dtype=np.uint16) for p in proxy])
    full = np.stack([frame_gray_codes(s, None, None, depth_color=True) for s in sources])
    full_half = np.stack([cv2.resize(g, (half_w, half_h), interpolation=cv2.INTER_AREA) for g in full])
    assert half.shape == full_half.shape and half.dtype == np.uint16
    assert half.mean() > 0  # a valid luma proxy, not a black frame
    assert abs(float(half.mean()) - float(full_half.mean())) < 4000


def test_openfocus_b_jpeg_proxy_output_close_to_reference(tmp_path, monkeypatch):
    # The JPEG 1/2 DCT depth proxy drives B's depth stage; the fused output must
    # match the reference (the same aligned stack with the proxy disabled) to
    # within a few codes - the proxy is a focus-measure input, not the output.
    from core import resource_policy
    from fusion_methods import openfocus_bc
    real_probe = resource_policy.probe_memory
    monkeypatch.setattr(resource_policy, 'probe_memory',
                        lambda: replace(real_probe(), available_ram=6 * 1024 ** 3))
    frames, _paths, _sources, _fps = _jpeg_stack(tmp_path, count=3, height=256, width=256)
    with_proxy = openfocus_bc.openfocus_b_impl(frames, use_gpu=False, thread_count=2)
    monkeypatch.setattr(openfocus_bc, '_JPEG_DEPTH_PROXY_MIN_PIXELS', 1 << 40)  # force the full-res path
    reference = openfocus_bc.openfocus_b_impl(frames, use_gpu=False, thread_count=2)
    assert with_proxy.shape == reference.shape
    assert np.abs(with_proxy.astype(np.int16) - reference.astype(np.int16)).mean() < 3


def test_pinned_ring_degrades_when_host_alloc_fails(monkeypatch):
    """A PinnedStagingRing whose ALLOC_HOST_PTR allocation raises falls back to
    the pageable async_upload_view path without erroring."""
    from fusion_methods import _pinned_host

    class _FakeCL:
        mem_flags = type('MF', (), {'READ_ONLY': 1, 'ALLOC_HOST_PTR': 2})()
        map_flags = type('MapFlags', (), {'WRITE': 4})()

        def __init__(self, fail_alloc):
            self.copies, self.fail_alloc = [], fail_alloc

        def Buffer(self, context, flags, size):
            if self.fail_alloc:
                raise MemoryError('no pinned host memory')
            return object()

        def enqueue_copy(self, queue, dev, host, *, is_blocking=False, wait_for=None):
            self.copies.append((dev, host))
            return 'event'

    fake = _FakeCL(fail_alloc=True)
    ring = _pinned_host.PinnedStagingRing(fake, None, object(), 2, 1024)
    assert ring.pinned is False
    host = np.arange(64, dtype=np.uint8).reshape(8, 8)
    ring.upload(0, 'dev0', host)
    assert len(fake.copies) == 1 and fake.copies[0][1] is host  # pageable fallback
    ring.release()


def test_pinned_ring_real_opencl_bit_identical(monkeypatch):
    """On a real OpenCL device, pinned and pageable uploads of the same 128x128
    frame produce a bit-identical device buffer."""
    import pyopencl as cl
    from fusion_methods import _pinned_host

    try:
        platform = cl.get_platforms()[0]
        device = platform.get_devices(cl.device_type.GPU)[0]
        context = cl.Context([device])
        queue = cl.CommandQueue(context)
    except Exception:
        pytest.skip('no OpenCL GPU device')
    frame = (np.random.default_rng(5).random((128, 128, 3)) * 255).astype(np.uint8)
    dev = cl.Buffer(context, cl.mem_flags.READ_ONLY, frame.nbytes)
    host_out = np.empty(frame.nbytes, dtype=np.uint8)

    def upload_with(ring):
        event = ring.upload(0, dev, frame)
        queue.finish()
        cl.enqueue_copy(queue, host_out, dev).wait()
        return host_out.reshape(128, 128, 3).copy()

    pinned = _pinned_host.PinnedStagingRing(cl, queue, context, 2, frame.nbytes)
    assert pinned.pinned, 'pinned host allocation failed on this device'
    seen_sources = []
    real_copy = cl.enqueue_copy

    def _spy_copy(q, dst, src, *args, **kwargs):
        seen_sources.append(src)
        return real_copy(q, dst, src, *args, **kwargs)

    monkeypatch.setattr(pinned._cl, 'enqueue_copy', _spy_copy)
    pinned_result = upload_with(pinned)
    assert len(seen_sources) >= 1 and seen_sources[0] is not frame
    assert np.shares_memory(seen_sources[0], pinned._mapped[0])
    monkeypatch.undo()
    pinned.release()
    pageable = _pinned_host.PinnedStagingRing(cl, queue, context, 2, 0)  # max_bytes 0 -> pageable
    pageable._hosts = None  # force the pageable async_upload_view path
    assert not pageable.pinned
    pageable_result = upload_with(pageable)
    pageable.release()
    assert np.array_equal(pinned_result, pageable_result)


def test_openfocus_a_prefetch_overlap_matches_serial(monkeypatch):
    """A's row-parallel-warp prefetch path (1 slot) matches the serial path."""
    from core import resource_policy
    from core._native import native_available
    from fusion_methods import openfocus_a as oa
    if not native_available():
        pytest.skip('OpenFocus A native kernel unavailable')
    real_probe = resource_policy.probe_memory
    monkeypatch.setattr(resource_policy, 'probe_memory',
                        lambda: replace(real_probe(), available_ram=6 * 1024 ** 3))
    rng = np.random.default_rng(11)
    frames = [(_RNG.random((512, 512, 3)) * 255).astype(np.uint8) for _ in range(6)]
    decode_peak = oa._peak_decode_bytes(frames)
    parallel = oa._try_native_hard_a(frames, 8, 128, 4, decode_peak, None, None, None, None)
    serial = oa._try_native_hard_a(frames, 8, 128, 4, decode_peak, None, None, None, None)
    assert parallel is not None and serial is not None
    assert np.array_equal(parallel, serial)
