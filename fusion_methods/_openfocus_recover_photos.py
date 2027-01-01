"""Photos for the detail recovery of OpenFocus B, which needs most of them twice, and how much it does at the same time.

A photo that has to be decoded and aligned again costs more than all that is worked out from
it, so photos are kept in between while there is memory to spare.
"""
from __future__ import annotations

from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from contextvars import copy_context
from math import prod
import os
from threading import BoundedSemaphore, Lock

import numpy as np

from core.frame_storage import frame_region, is_mapped_frame

AT_ONCE = 8                 # photos held together
AHEAD = 6                   # most photos read at the same time in a render
HELD_BYTES = 1 << 30
KEPT_BYTES = 8 << 30        # most bytes of photos kept from the first time they are needed for the second


def photo_bytes(frames, shape):
    """RAM that one photo takes once it is read for a picture of ``shape``, and that reading it takes, with the photo itself."""
    from core.source_frames import frame_resolution_bytes
    held = read = 0
    for frame in frames:
        if frame.shape[:2] != tuple(shape[:2]) or frame.dtype not in (np.uint8, np.uint16):     # it is converted
            held = max(held, 2 * prod(shape))
            read = max(read, frame_resolution_bytes(frame, metadata_only=True) + 8 * (frame.size + prod(shape)))
        elif not isinstance(frame, np.ndarray):         # others are in memory anyway
            held = max(held, frame.nbytes)
            read = max(read, frame.nbytes, frame_resolution_bytes(frame, metadata_only=True))
    return held, read


def readers_for(free, held, read, threads=None):
    """How many photos may be read at the same time while others are worked on: they take at most a quarter of ``free`` bytes."""
    if threads == 1 or free < held + read:
        return 0
    processors = os.cpu_count() or 1
    return max(1, min(AHEAD, threads or AHEAD, max(2, processors // 2), max(3, processors // 4), free // (4 * max(1, held + read))))


def reading_scope(readers, threads=None):
    """The context for reading photos, and how many threads each takes: together they unpack and align with at most ``threads``.

    Several at once unpack a TIFF with two threads each at most.
    """
    from core.registration import deferred_warp_threads
    from core.source_frames import _tiff_workers, source_tiff_workers
    each = None if threads is None else max(1, threads // max(1, readers))
    unpack = _tiff_workers.get() if readers <= 1 else min(2, max(1, (os.cpu_count() or 1) // readers))
    with source_tiff_workers(unpack if each is None else min(unpack or each, each)), (
            nullcontext() if each is None else deferred_warp_threads(each)):
        return copy_context(), each or 1


def run_each(function, items, threads):
    """Results of ``function`` for all items, in order; one thread means the caller's own."""
    if threads <= 1:
        yield from map(function, items)
        return
    with ThreadPoolExecutor(threads) as pool:
        yield from pool.map(function, items)


class Turns:
    """Lets at most ``count`` threads work at the same time; ``None`` sets no limit."""

    def __init__(self, count):
        self._free, self._lock = None if count is None else BoundedSemaphore(count), Lock()

    def taking(self, function, threads=1):
        """``function``, waiting for its turn with so many threads."""
        if self._free is None:
            return function

        def one(*args):
            with self._lock:            # one at a time, so that no two wait for what the other has
                for _ in range(threads):
                    self._free.acquire()
            try:
                return function(*args)
            finally:
                self._free.release(threads)
        return one


class PhotosTwice:
    """The photos that ``read(index)`` gives, first one after the other and then in groups.

    ``room`` is how many bytes of them may be kept in between, ``readers`` how many are read at the
    same time while others are worked on, ``start`` the first photo that is needed a second time and
    ``together`` the size of a group. Without ``readers`` the caller reads every photo when it is needed.
    """

    def __init__(self, read, count, readers, room=0, start=0, together=AT_ONCE):
        self._read, self._count, self._readers, self._together = read, count, readers, together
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
        if not ahead:
            for place, index in enumerate(needed):
                cancel()
                use(index, self.first(index), place + 1)
            return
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
        size = max(1, min(self._together, HELD_BYTES // max(1, frame_bytes) - 2))
        held, stop, count = {}, first, self._count
        for index in [index for index in self.kept if index < first - 1]:
            del self.kept[index]
        while stop < count:
            start, stop = stop, min(stop + size, count)
            wanted = range(max(0, start - 1), min(count, stop + 1))
            for index in [index for index in held if index not in wanted]:
                del held[index]         # the user of the group before has the same ``held``
            missing = [index for index in wanted if index not in held]
            for index, photo in zip(missing, run_each(self.again, missing, self._readers)):
                held[index] = photo
                told(index)
                del photo
            yield range(start, stop), held


def needs(shape, channels=3):
    """RAM of the step besides the photos and what can go to temporary files: for itself, for each more thread, and for each more photo searched together."""
    from fusion_methods._openfocus_recover import _RIM_PAD, _TILE, cell_size
    pixels, cells = shape[0] * shape[1], shape[0] * shape[1] // cell_size(*shape[:2]) ** 2
    tile = prod(min(side, _TILE + 2 * _RIM_PAD) for side in shape[:2]) * (30 + 28 * channels)
    # Measured. What takes the most is judging the cover, the correction, or the search for pieces that stand alone.
    least = max(4 * pixels + (75 + 30 * channels) * cells, 7 * pixels + (50 + 15 * channels) * cells + tile,
                16 * pixels + (40 + 12 * channels) * cells)
    return least + 4 * 1024 * 1024, max(tile, (10 + 12 * channels) * cells), (4 + 4 * channels) * cells


def admit(frames, shape, more=0):
    """Check that the step fits into memory, with ``more`` bytes that can go to temporary files; the arguments for ``fit``."""
    from core import frame_storage, resource_policy
    from core.multi_focus_fusion import memory_budget_bytes
    (held, read), channels = photo_bytes(frames, shape), 1 if len(shape) == 2 else min(3, shape[2])
    room = resource_policy.frame_ram_budget(resource_policy.probe_memory()) - frame_storage.ram_snapshot_bytes()
    shared = min(max(0, room), 6 * channels * shape[0] * shape[1] + more)
    free = resource_policy.require_memory(needs(shape, channels)[0] + 2 * held + read + shared, user_limit=memory_budget_bytes())
    return free - shared, held, read


class AtOnce:
    """How much of the step is done at the same time. The result does not depend on it."""

    together = AT_ONCE          # photos searched together
    room = 0                    # bytes of photos that may be kept until they are needed again
    threads = None              # most threads that work at the same time
    _spare = float('inf')       # bytes of RAM for places between two photos; beyond that they go to temporary files

    def __init__(self):
        self._workers, self._turns = max(1, min(8, (os.cpu_count() or 1) // 2)), Turns(None)
        self.readers = min(3, max(2, self._workers))        # photos read at the same time

    def fit(self, free, held, read, channels=3, threads=None):
        """Do as much as ``free`` bytes of RAM and ``threads`` allow. ``held`` and ``read`` are what a photo and reading it take.

        Spare memory goes to threads first, then to photos that are searched together, read ahead or kept.
        """
        least, worker, view = needs(self.shape, channels)
        free = max(0, free - least - 2 * held - read)
        if threads:
            self.threads, self._workers, self._turns = threads, min(self._workers, threads), Turns(threads)
        self._workers = min(self._workers, 1 + free // worker)
        free -= (self._workers - 1) * worker
        self.together = min(AT_ONCE, 1 + free // (held + view))
        free -= (self.together - 1) * (held + view)
        self.room, self.readers, self._spare = min(KEPT_BYTES, free // 2), readers_for(free, held, read, threads), free // 4

    def _each(self, function, items, done=None):
        """Results of ``function`` for all items; ``done(count)`` is told how many are finished."""
        results = []
        for result in run_each(self._turns.taking(function), items, self._workers):
            results.append(result)
            if done is not None:
                done(len(results))
        return results

    def photos(self, photo, start=0):
        """Reads the photos that ``photo(index)`` gives, counted from the near end; from ``start`` on they are needed twice."""
        scope, each = reading_scope(self.readers, self.threads)
        read = self._turns.taking(lambda index: scope.copy().run(photo, self.from_near(index)), each)
        return PhotosTwice(read, self.count, self.readers, self.room, start, self.together)
