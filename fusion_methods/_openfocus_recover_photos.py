"""Photos for the detail recovery of OpenFocus B, which needs most of them twice.

A photo that has to be decoded and aligned again costs more than all that is worked out from
it, so photos are kept in between while there is memory to spare.
"""
from __future__ import annotations

from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from contextvars import copy_context
import os
from threading import Lock

import numpy as np

from core.frame_storage import frame_region, is_mapped_frame

AT_ONCE = 8                 # photos held together
AHEAD = 6                   # most photos read at the same time in a render
HELD_BYTES = 1 << 30
KEPT_BYTES = 8 << 30        # most bytes of photos kept from the first time they are needed for the second


def readers_for(frames, output, free, threads=None):
    """How many photos may be read at the same time: they take at most a quarter of ``free`` bytes, and one runs on several processors."""
    from core.source_frames import frame_resolution_bytes
    from fusion_methods._openfocus_execution import _current

    def needed(frame):
        plain = frame.shape[:2] == output.shape[:2] and frame.dtype in (np.uint8, np.uint16)
        return frame_resolution_bytes(frame, metadata_only=True) + (2 * frame.nbytes if plain else 8 * (frame.size + output.size))

    threads, processors = threads or getattr(_current.get(), 'thread_count', None) or AHEAD, os.cpu_count() or 1
    return max(1, min(AHEAD, threads, max(2, processors // 2), max(3, processors // 4), free // (4 * max(map(needed, frames)))))


def reading_scope(readers):
    """The context for reading threads: they align photos with the merge's threads, and several at once unpack a TIFF with two threads each at most."""
    from core.source_frames import source_tiff_workers
    with source_tiff_workers(min(2, max(1, (os.cpu_count() or 1) // readers))) if readers > 1 else nullcontext():
        return copy_context()


class PhotosTwice:
    """The photos that ``read(index)`` gives, first one after the other and then in groups.

    ``room`` is how many bytes of them may be kept in between, ``readers`` how many are read at the
    same time, and ``start`` the first photo that is needed a second time.
    """

    def __init__(self, read, count, readers, room=0, start=0):
        self._read, self._count, self._readers = read, count, readers
        self._room, self._start, self._lock, self.kept = room, start, Lock(), {}

    def first(self, index):
        """A photo, for the first time.

        A copy is kept. The photo itself may be part of a larger one, and it may count toward the memory that all
        frames of a render share: once that is full, they go to temporary files. A mapped source file is at hand anyway.
        """
        pixels, scale = self._read(index)
        with self._lock:
            keep = index >= self._start and pixels.nbytes <= self._room and (pixels.flags.writeable or not is_mapped_frame(pixels))
            if keep:
                self._room -= pixels.nbytes
        if keep:
            with frame_region(pixels) as whole:
                pixels = np.array(whole)
            self.kept[index] = pixels, scale
        return pixels, scale

    def again(self, index):
        """A photo that is not needed after this."""
        return self.kept.pop(index, None) or self._read(index)

    def in_turn(self, needed, cancel, use):
        """``use(index, photo, how many)`` for the photos in ``needed``, for the first time.

        No photo is still being read when this ends, also when ``cancel`` or ``use`` raises.
        """
        ahead = self._readers
        with ThreadPoolExecutor(ahead) as pool:
            waiting = deque(pool.submit(self.first, index) for index in needed[:ahead])
            for place, index in enumerate(needed):
                cancel()
                photo = waiting.popleft().result()
                waiting.extend(pool.submit(self.first, later) for later in needed[place + ahead:place + ahead + 1])
                use(index, photo, place + 1)
                del photo

    def groups(self, first, frame_bytes, told=lambda index: None):
        """Photos from ``first`` to the far end, in groups with one more photo on either side; ``told`` gets the last one read."""
        size = max(1, min(AT_ONCE, HELD_BYTES // max(1, frame_bytes) - 2))
        held, stop, count = {}, first, self._count
        for index in [index for index in self.kept if index < first - 1]:
            del self.kept[index]
        with ThreadPoolExecutor(self._readers) as pool:
            while stop < count:
                start, stop = stop, min(stop + size, count)
                wanted = range(max(0, start - 1), min(count, stop + 1))
                for index in [index for index in held if index not in wanted]:
                    del held[index]         # the user of the group before has the same ``held``
                missing = [index for index in wanted if index not in held]
                for index, photo in zip(missing, pool.map(self.again, missing)):
                    held[index] = photo
                    told(index)
                yield range(start, stop), held
