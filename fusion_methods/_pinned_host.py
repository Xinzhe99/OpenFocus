"""Pinned (page-locked) host staging for OpenCL host-to-device uploads.

Up to ``slots`` ``CL_MEM_ALLOC_HOST_PTR`` buffers are persistently mapped once
so async ``enqueue_copy`` transfers stream directly from page-locked host
memory without per-frame map/unmap overhead. Any allocation or map failure
degrades the whole ring cleanly to the pageable ``async_upload_view`` path.
"""
from __future__ import annotations

import numpy as np

from core.frame_storage import async_upload_view
from utils.logging_setup import get_logger

_LOG = get_logger(__name__)


def _wait_event(event, cancel=None):
    if cancel is not None:
        cancel()
    if event is not None and hasattr(event, 'wait'):
        event.wait()


class PinnedStagingRing:
    """Up to ``slots`` persistently mapped pinned host buffers for async H2D."""

    def __init__(self, cl, queue, context, slots, max_bytes):
        self._cl, self._queue, self._context = cl, queue, context
        self._slots, self._max_bytes = max(1, int(slots)), max(0, int(max_bytes))
        self._events = [None] * self._slots
        self._hosts = None
        self._mapped = None
        if self._max_bytes <= 0:
            return
        hosts, mapped = [], []
        try:
            flags = cl.mem_flags.READ_ONLY | cl.mem_flags.ALLOC_HOST_PTR
            for _ in range(self._slots):
                buf = cl.Buffer(context, flags, self._max_bytes)
                hosts.append(buf)
                arr, _ev = cl.enqueue_map_buffer(
                    queue, buf, cl.map_flags.WRITE, 0, (self._max_bytes,), np.uint8, is_blocking=True,
                )
                mapped.append(arr)
            self._hosts, self._mapped = hosts, mapped
        except Exception as exc:
            _LOG.debug('Pinned staging ring init failed; falling back to pageable uploads', exc_info=exc)
            for arr in mapped:
                try:
                    arr.base.release()
                except Exception as rel_exc:
                    _LOG.debug('Pinned buffer unmap cleanup failed', exc_info=rel_exc)
            for buf in hosts:
                try:
                    buf.release()
                except Exception as rel_exc:
                    _LOG.debug('Pinned buffer release cleanup failed', exc_info=rel_exc)

    @property
    def pinned(self):
        return self._hosts is not None and self._mapped is not None

    def upload(self, slot, dev_buf, host_array, *, wait_for=None):
        if self._events[slot] is not None:
            _wait_event(self._events[slot], None)
            self._events[slot] = None
        if not self.pinned or host_array.nbytes > self._max_bytes:
            return self._cl.enqueue_copy(self._queue, dev_buf, async_upload_view(host_array),
                                         is_blocking=False, wait_for=wait_for)
        view = self._mapped[slot][:host_array.nbytes].view(host_array.dtype).reshape(host_array.shape)
        np.copyto(view, host_array)
        event = self._cl.enqueue_copy(self._queue, dev_buf, async_upload_view(view), is_blocking=False, wait_for=wait_for)
        self._events[slot] = event
        return event

    def finish(self):
        for slot in range(len(self._events)):
            if self._events[slot] is not None:
                _wait_event(self._events[slot], None)
                self._events[slot] = None

    def release(self):
        self.finish()
        if self._mapped is not None:
            for arr in self._mapped:
                try:
                    arr.base.release()
                except Exception as exc:
                    _LOG.debug('Pinned host buffer unmap failed', exc_info=exc)
            self._mapped = None
        if self._hosts is not None:
            for host in self._hosts:
                try:
                    host.release()
                except Exception as exc:
                    _LOG.debug('Pinned host buffer release failed', exc_info=exc)
            self._hosts = None
