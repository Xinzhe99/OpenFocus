"""Pinned upload buffers on discrete GPUs, and the fallback without them."""

import numpy as np
import pytest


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
