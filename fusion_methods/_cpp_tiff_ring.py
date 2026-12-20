"""Compile direct uncompressed RGB TIFF stacks into a zero-GIL ring-fuser plan."""
from __future__ import annotations

from dataclasses import dataclass
from functools import partial
import math
import os
import sys
from typing import NamedTuple

import numpy as np


@dataclass(frozen=True)
class TiffRingPlan:
    paths: list
    offsets: list
    byte_counts: list
    big_endian: bool
    swap_rb: bool
    in_h: int
    in_w: int
    out_h: int
    out_w: int
    dtype: np.dtype
    matrices: np.ndarray
    gains: np.ndarray
    normalize_gains: tuple = ()


class RingConcurrency(NamedTuple):
    num_slots: int
    producer_workers: int
    warp_threads: int
    fuse_threads: int


def _is_lanczos(interpolation):
    return interpolation is None or str(interpolation).lower() == 'lanczos'


def _parse_frame_chain(frame):
    """Return ``(raw_tiff_source, dst_to_src, gain_processor, gain_source)`` or None."""
    from core import _lanczos_warp as lw
    from core.source_frames import (
        ProcessedFrame, SourceFrame, _ExposureGain, _crop_pixels, _match_alignment_processor,
    )

    if tuple(frame.shape)[2:] != (3,) or len(frame.shape) != 3:
        return None
    node = frame
    inverse = np.eye(3, dtype=np.float64)
    warp_seen = False
    crop_offset = (0, 0)
    gain_processor = gain_source = None
    while isinstance(node, ProcessedFrame):
        processor = node.processor
        matched = _match_alignment_processor(processor)
        if matched is not None:
            if warp_seen:
                return None
            kind, target_obj, interp, _cancel = matched
            if kind == 'perspective':
                if not _is_lanczos(getattr(target_obj, 'interpolation', 'lanczos')):
                    return None
                try:
                    matrix = np.asarray(
                        target_obj.matrix,
                        dtype=getattr(target_obj, 'matrix_dtype', np.asarray(target_obj.matrix).dtype),
                    ).reshape(3, 3)
                except (AttributeError, TypeError, ValueError):
                    return None
                inv9 = lw._inverse(matrix, 0)  # cv2.INTER_LANCZOS4 forward map
                if inv9 is None:
                    return None
                inverse = inv9.reshape(3, 3)
            elif kind == 'alignment':
                if interp is None:
                    if not target_obj.is_identity:
                        return None
                elif not _is_lanczos(interp):
                    return None
                else:
                    try:
                        inverse = np.asarray(target_obj.inverse_matrix, np.float64).reshape(3, 3)
                    except (AttributeError, TypeError, ValueError):
                        return None
                    if not np.isfinite(inverse).all():
                        return None
            else:
                return None
            warp_seen = True
            node = node.source
            continue
        if isinstance(processor, partial) and processor.func is _crop_pixels:
            if warp_seen:
                return None
            kw = processor.keywords
            try:
                x0, y0 = int(kw['x']), int(kw['y'])
            except (KeyError, TypeError, ValueError):
                return None
            if kw.get('channels') not in (None, 3) or x0 < 0 or y0 < 0:
                return None
            crop_offset = (crop_offset[0] + x0, crop_offset[1] + y0)
            node = node.source
            continue
        if type(processor) is _ExposureGain:
            if warp_seen or gain_processor is not None or processor.normalize:
                return None
            gain_processor, gain_source = processor, node.source
            node = node.source
            continue
        return None
    if not isinstance(node, SourceFrame) or node._rgb_tiff_offset is None:
        return None
    if crop_offset != (0, 0):
        left, top = crop_offset
        inverse = inverse @ np.array([[1, 0, left], [0, 1, top], [0, 0, 1]], np.float64)
    return node, inverse, gain_processor, gain_source


def _resolve_gain(gain_processor, gain_source, dtype):
    """Exact float32 BGR ``(g0, g1, g2)`` and target-normalized uint16 mode."""
    if gain_processor is None:
        return np.ones(3, dtype=np.float32), False
    gain = gain_processor.gain
    if gain is None:
        target = gain_processor.target
        if target is None:
            return None, False
        from core.source_frames import resolve_frame, without_source_cache_growth, without_storing_resolved_frames
        from utils.image_utils import _exposure_gain_for_means, _exposure_mean
        with without_source_cache_growth(), without_storing_resolved_frames():
            inner = resolve_frame(gain_source, should_cancel=gain_processor.should_cancel)
        mean = _exposure_mean(inner, gain_processor.should_cancel, normalize_uint16=True,
                              match_rgb=isinstance(target, tuple))
        gain = _exposure_gain_for_means(mean, target)
        gain_processor.gain = gain
    if gain is None:
        return None, False
    if isinstance(gain, (int, float, np.integer, np.floating)):
        value = float(gain)
        if not math.isfinite(value):
            return None, False
        values = (value, value, value)
    elif isinstance(gain, (tuple, list, np.ndarray)):
        values = tuple(float(v) for v in gain)
        if len(values) != 3 or not all(math.isfinite(v) for v in values):
            return None, False
    else:
        return None, False
    normalize = (dtype == np.dtype(np.uint16) and gain_processor.target is not None
                 and any(value != 1.0 for value in values))
    return np.asarray(values, dtype=np.float32), normalize


def extract_tiff_ring_plan(frames, out_shape):
    """Build a disk-streaming TIFF ring plan for qualifying source frames, else None."""
    from core.source_frames import ProcessedFrame, SourceFrame

    frames = list(frames)
    if not frames or len(frames) > 65536 or len(out_shape) < 2:
        return None
    out_h, out_w = int(out_shape[0]), int(out_shape[1])
    if out_h <= 0 or out_w <= 0 or (len(out_shape) >= 3 and int(out_shape[2]) != 3):
        return None
    paths, offsets, counts, matrices, parsed_gains = [], [], [], [], []
    in_shape = dtype = big_endian = None
    for frame in frames:
        if not isinstance(frame, (SourceFrame, ProcessedFrame)):
            return None
        if tuple(frame.shape) != (out_h, out_w, 3):
            return None
        found = _parse_frame_chain(frame)
        if found is None:
            return None
        source, inverse, gain_processor, gain_source = found
        shape = tuple(source.shape)
        if (len(shape) != 3 or shape[2] != 3 or source.dtype not in (np.uint8, np.uint16)
                or source.orientation != 1 or source.scale != 1.0 or source.linear_metadata is not None
                or not source.path or not os.path.isfile(source.path)):
            return None
        current_dtype = np.dtype(source.dtype)
        if in_shape is None:
            in_shape, dtype = shape, current_dtype
            big_endian = bool(current_dtype.byteorder == '>'
                              or (current_dtype.byteorder == '=' and sys.byteorder == 'big'))
        elif shape != in_shape or current_dtype != dtype:
            return None
        offset = int(source._rgb_tiff_offset)
        if offset < 0:
            return None
        paths.append(str(source.path))
        offsets.append(offset)
        counts.append(int(source.nbytes))
        matrices.append(np.asarray(inverse, dtype=np.float64).reshape(3, 3))
        parsed_gains.append((gain_processor, gain_source))
    gains, normalize_gains = [], []
    for gain_processor, gain_source in parsed_gains:
        gain, normalize = _resolve_gain(gain_processor, gain_source, dtype)
        if gain is None:
            return None
        gains.append(gain)
        normalize_gains.append(normalize)
    return TiffRingPlan(
        paths=paths,
        offsets=offsets,
        byte_counts=counts,
        big_endian=bool(big_endian),
        swap_rb=True,
        in_h=int(in_shape[0]),
        in_w=int(in_shape[1]),
        out_h=out_h,
        out_w=out_w,
        dtype=dtype,
        matrices=np.ascontiguousarray(np.stack(matrices), dtype=np.float64),
        gains=np.ascontiguousarray(np.stack(gains), dtype=np.float32),
        normalize_gains=tuple(normalize_gains),
    )


def _ram_budget_bytes():
    from core.multi_focus_fusion import memory_budget_bytes
    try:
        budget = int(memory_budget_bytes())
    except (TypeError, ValueError):
        return 0
    return budget if budget > 0 else 0


def choose_ring_concurrency(n_threads, num_frames, frame_bytes):
    """Bounded ring slots and split producer/consumer threads for full overlap."""
    n_threads = max(1, int(n_threads or 1))
    num_frames = max(1, int(num_frames or 1))
    frame_bytes = max(1, int(frame_bytes or 1))
    if frame_bytes >= 32 * 1024 * 1024 or n_threads >= 4:
        # One producer and two ring slots keep buffer RAM at 3 x frame_bytes while
        # the producer's row-parallel warp overlaps the consumer's fusion threads.
        producer = 1
        slots = 2
        warp_threads = max(1, n_threads // 2)
        fuse_threads = max(1, n_threads - warp_threads)
    else:
        producer = min(4, max(1, n_threads // 2), num_frames)
        slots = 2
        warp_threads = 1
        fuse_threads = max(1, n_threads - producer) if n_threads > 1 else 1
    return RingConcurrency(
        num_slots=slots,
        producer_workers=producer,
        warp_threads=warp_threads,
        fuse_threads=fuse_threads,
    )
