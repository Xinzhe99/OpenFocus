"""Copies of aligned photos without the camera's hot and dead pixels.

A defect has to be repaired before alignment, which moves it. For a second look at photos
that are aligned already, these copies repeat the same alignment and other steps on the
repaired picture; the photos themselves stay as they are.
"""
from __future__ import annotations

from dataclasses import fields, replace
from functools import partial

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


def repaired_photos(frames, should_cancel=None):
    """The photos with their hot and dead pixels repaired before alignment and all other steps.

    ``frames`` itself when there is nothing to repair, when that is done already, or when the
    photos do not lead back to their files.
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
    if len({(photo.shape, photo.dtype) for photo in photos}) != 1:
        return frames
    try:
        repaired = repair_persistent_defects(photos, should_cancel)
    except ResourceLimitError as exc:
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
