"""Copies of aligned photos without the camera's hot and dead pixels.

A defect has to be repaired before alignment, which moves it. For a second look at photos
that are aligned already, these copies repeat the same alignment and other steps on the
repaired picture; the photos themselves stay as they are.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from contextvars import copy_context
from dataclasses import fields, replace
from functools import partial
from threading import Event

from core._known_defects import known_without_defects
from core._registration_perspective import _DescriptorSource
from core.openfocus_alignment import apply_alignment_region
from core.source_frames import (
    PreparedFrame, ProcessedFrame, RepairedFrame, RetainedFrame, SourceFrame, _match_alignment_processor,
)
from utils.logging_setup import get_logger

logger = get_logger(__name__)


def _for_repaired(processor, photo):
    """The same alignment for the repaired ``photo``, not bound to the exact pixels it was measured on.

    A repair moves nothing, so the alignment still holds. The file is checked when it is decoded.
    """
    if isinstance(processor, partial) and processor.func is apply_alignment_region:     # Align & Crop
        warp = processor.keywords['transform']
    elif (matched := _match_alignment_processor(processor)) is not None:
        warp = matched[1]
    else:
        return processor
    warp = replace(warp, source=_DescriptorSource(photo))
    if isinstance(processor, partial):
        return partial(processor.func, *processor.args, **{**processor.keywords, 'transform': warp})
    return warp


class RepairSearch:
    """:func:`repaired_photos` in the background, while a render still works on something else.

    The search only reads the files, so it gives the same result at any time. Close it before
    the render ends, also after an error: it stops the search and waits for its threads.
    """

    def __init__(self, frames, should_cancel=None):
        self._stop, self._frames, self._should_cancel = Event(), frames, should_cancel
        self._pool = ThreadPoolExecutor(1, thread_name_prefix='openfocus-repair')
        self._found = self._pool.submit(copy_context().run, partial(repaired_photos, frames, self._stopped, strict=True))

    def _stopped(self):
        return self._stop.is_set() or (self._should_cancel is not None and self._should_cancel())

    def result(self):
        """The repaired photos. Looks again if memory was short beside the other work."""
        from core.resource_policy import ResourceLimitError
        try:
            return self._found.result()
        except (ResourceLimitError, MemoryError):
            return repaired_photos(self._frames, self._should_cancel)

    def close(self):
        self._stop.set()
        self._pool.shutdown(wait=True, cancel_futures=True)

    def __enter__(self):
        return self

    def __exit__(self, *_exc):
        self.close()


def repaired_photos(frames, should_cancel=None, *, strict=False):
    """The photos with their hot and dead pixels repaired before alignment and all other steps.

    ``frames`` itself when there is nothing to repair, as an earlier search of the same photos
    may have found, when that is done already, or when the photos do not lead back to their
    files. Also when memory is short, unless ``strict``.
    """
    from core.resource_policy import ResourceLimitError
    from utils.fixed_marks import is_sensor_repair
    from utils.sensor_cleanup import repair_persistent_defects
    chains, photos = [], []
    for frame in frames:
        chain = []
        while isinstance(frame, ProcessedFrame):
            if isinstance(frame, PreparedFrame):
                frame = frame.made_from
                continue
            if is_sensor_repair(frame.processor):
                return frames
            if not isinstance(frame, RetainedFrame):        # its pixels are from before the repair
                chain.append(frame)
            frame = frame.source
        if not isinstance(frame, SourceFrame):
            return frames
        chains.append(chain)
        photos.append(frame)
    if known_without_defects(photos) or len({(photo.shape, photo.dtype) for photo in photos}) != 1:
        return frames
    try:
        repaired = repair_persistent_defects(photos, should_cancel)
    except ResourceLimitError as exc:
        if strict:
            raise
        logger.warning('Not enough memory to look for hot pixels: %s', exc)
        return frames
    if repaired is photos:
        return frames
    result = []
    for frame, chain in zip(repaired, chains):
        frame = RepairedFrame(**{item.name: getattr(frame, item.name) for item in fields(frame)})
        for step in reversed(chain):
            frame = replace(step, source=frame, processor=_for_repaired(step.processor, frame))
        result.append(frame)
    return result
