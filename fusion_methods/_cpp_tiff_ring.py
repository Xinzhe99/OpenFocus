"""Compile direct uncompressed and PackBits RGB TIFF stacks into a zero-GIL ring-fuser plan."""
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
    big_endians: tuple[bool, ...] | None = None
    compressions: tuple[int, ...] | None = None
    rows_per_strip: tuple[int, ...] | None = None
    strip_offsets: tuple[tuple[int, ...], ...] | None = None
    strip_byte_counts: tuple[tuple[int, ...], ...] | None = None


class RingConcurrency(NamedTuple):
    num_slots: int
    producer_workers: int
    warp_threads: int
    fuse_threads: int


def _is_lanczos(interpolation):
    return interpolation is None or str(interpolation).lower() == 'lanczos'


def _is_classic_tiff_source(node) -> bool:
    return (
        not node.raw_sensor_shape
        and node.linear_metadata is None
        and node.orientation == 1
        and node.scale == 1.0
        and not node.transforms
        and bool(node.path)
        and os.path.splitext(str(node.path))[1].lower() in ('.tif', '.tiff')
    )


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
    if not isinstance(node, SourceFrame):
        return None
    if node._rgb_tiff_offset is None and not _is_classic_tiff_source(node):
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


def _probe_strip_rgb_tiff(source, shape, current_dtype):
    """Probe IFD0 of an uncompressed or PackBits strip RGB TIFF, or return None."""
    import tifffile

    if source.page != 0:
        return None
    source.validate_source()
    try:
        file_size = os.path.getsize(source.path)
        with tifffile.TiffFile(source.path) as tif:
            if len(tif.pages) != 1:
                return None
            page = tif.pages[0]
            if (page.is_tiled
                    or int(page.photometric) != 2
                    or int(getattr(page, 'planarconfig', 1) or 1) != 1
                    or page.samplesperpixel != 3
                    or page.axes != 'YXS'):
                return None
            compression = int(page.compression)
            if compression not in (1, 32773):
                return None
            if int(getattr(page, 'predictor', 1) or 1) != 1:
                return None
            if (page.bitspersample != current_dtype.itemsize * 8
                    or page.dtype is None
                    or page.dtype.kind != 'u'
                    or page.dtype.itemsize != current_dtype.itemsize
                    or tuple(page.shape) != shape):
                return None
            raw_offsets = page.dataoffsets
            raw_counts = page.databytecounts
            if not raw_offsets or not raw_counts or len(raw_offsets) != len(raw_counts):
                return None
            offsets = tuple(int(o) for o in raw_offsets)
            counts = tuple(int(c) for c in raw_counts)
            if any(o < 0 or c < 0 or o + c > file_size for o, c in zip(offsets, counts)):
                return None
            in_h = int(shape[0])
            raw_rps = int(getattr(page, 'rowsperstrip', 0) or 0)
            rps = min(raw_rps, in_h) if raw_rps > 0 else in_h
            if compression == 1:
                if sum(counts) != int(source.nbytes):
                    return None
            else:
                expected_strips = (in_h + rps - 1) // rps
                if len(offsets) != expected_strips or any(c == 0 for c in counts):
                    return None
            big_endian = bool(tif.byteorder == '>')
    except (OSError, tifffile.TiffFileError, ValueError, TypeError, KeyError, IndexError):
        return None
    return compression, rps, offsets, counts, big_endian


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
    big_endians = []
    compressions, rows_per_strip_list = [], []
    strip_offsets_list, strip_byte_counts_list = [], []
    has_strip_or_compressed = False
    in_shape = dtype = None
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
                or source.raw_sensor_shape or source.transforms
                or not source.path or not os.path.isfile(source.path)):
            return None
        current_dtype = np.dtype(source.dtype)
        if in_shape is None:
            in_shape, dtype = shape, current_dtype
        elif shape != in_shape or current_dtype != dtype:
            return None
        if source._rgb_tiff_offset is not None:
            offset = int(source._rgb_tiff_offset)
            if offset < 0:
                return None
            source.validate_source()
            frame_big_endian = bool(
                current_dtype.byteorder == '>'
                or (current_dtype.byteorder == '=' and sys.byteorder == 'big')
            )
            compression = 1
            rps = int(shape[0])
            s_offsets = ()
            s_counts = ()
            byte_count = int(source.nbytes)
        else:
            probed = _probe_strip_rgb_tiff(source, shape, current_dtype)
            if probed is None:
                return None
            compression, rps, s_offsets, s_counts, frame_big_endian = probed
            offset = s_offsets[0]
            byte_count = sum(s_counts)
            if compression == 1 and len(s_offsets) == 1:
                s_offsets = ()
                s_counts = ()
            else:
                has_strip_or_compressed = True
        paths.append(str(source.path))
        offsets.append(offset)
        counts.append(byte_count)
        big_endians.append(frame_big_endian)
        compressions.append(compression)
        rows_per_strip_list.append(rps)
        strip_offsets_list.append(s_offsets)
        strip_byte_counts_list.append(s_counts)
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
        big_endian=bool(big_endians[0]),
        swap_rb=True,
        in_h=int(in_shape[0]),
        in_w=int(in_shape[1]),
        out_h=out_h,
        out_w=out_w,
        dtype=dtype,
        matrices=np.ascontiguousarray(np.stack(matrices), dtype=np.float64),
        gains=np.ascontiguousarray(np.stack(gains), dtype=np.float32),
        normalize_gains=tuple(normalize_gains),
        big_endians=tuple(big_endians),
        compressions=tuple(compressions) if has_strip_or_compressed else None,
        rows_per_strip=tuple(rows_per_strip_list) if has_strip_or_compressed else None,
        strip_offsets=tuple(strip_offsets_list) if has_strip_or_compressed else None,
        strip_byte_counts=tuple(strip_byte_counts_list) if has_strip_or_compressed else None,
    )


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


def run_tiff_ring(native, fn_name, plan, output, n_threads, *method_args,
                  progress_callback=None, progress_total=None, should_cancel=None,
                  extra_kwargs=None):
    """Admit memory, run one native TIFF ring fuser, and report progress.

    Returns False when the ring buffers cannot be admitted so the caller can
    fall back to its frame-at-a-time path; True once the native ring returned.
    """
    from core import _lanczos_warp as _lw
    from core.raw_sessions import admit_releasing_kept
    from core.resource_policy import ResourceLimitError, require_memory
    from fusion_methods.openfocus_depth import _as_nd

    itemsize = np.dtype(plan.dtype).itemsize
    n_frames = len(plan.paths)
    frame_bytes = max(plan.in_h * plan.in_w * 3 * itemsize, plan.out_h * plan.out_w * 3 * itemsize)
    conf = choose_ring_concurrency(n_threads, n_frames, frame_bytes)
    comp_bytes = 0
    if plan.compressions is not None and any(c == 32773 for c in plan.compressions):
        max_comp = max(
            (sum(cnts) if cnts else cnt)
            for cnt, cnts in zip(plan.byte_counts, plan.strip_byte_counts)
        )
        comp_bytes = conf.producer_workers * int(max_comp)
    ring_bytes = (conf.num_slots + conf.producer_workers) * frame_bytes + comp_bytes + int(output.nbytes)
    try:
        admit_releasing_kept(lambda: require_memory(ring_bytes))
    except ResourceLimitError:
        return False

    on_frame_cb = None
    if progress_callback is not None or should_cancel is not None:
        total = n_frames if progress_total is None else progress_total

        def _on_frame(done):
            if progress_callback is not None:
                progress_callback(int(done), total)
            return bool(should_cancel is not None and should_cancel())

        on_frame_cb = _on_frame

    big_endian_flags = (
        list(plan.big_endians)
        if plan.big_endians is not None
        else [plan.big_endian] * n_frames
    )
    kwargs = dict(extra_kwargs or {})
    if plan.compressions is not None:
        kwargs['compressions'] = list(plan.compressions)
        kwargs['rows_per_strip'] = list(plan.rows_per_strip)
        kwargs['strip_offsets'] = [list(s) for s in plan.strip_offsets]
        kwargs['strip_byte_counts'] = [list(s) for s in plan.strip_byte_counts]

    summary = getattr(native, fn_name)(
        plan.paths, plan.offsets, plan.byte_counts,
        big_endian_flags, [plan.swap_rb] * n_frames,
        plan.in_h, plan.in_w, itemsize,
        plan.matrices, plan.gains, _lw.weight_table(plan.dtype),
        _as_nd(output), plan.out_h, plan.out_w, *method_args,
        num_slots=conf.num_slots, producer_workers=conf.producer_workers,
        fuse_threads=conf.fuse_threads, allow_simd=True, cancel_at=-1,
        gain_normalize_flags=list(plan.normalize_gains),
        warp_threads=conf.warp_threads, on_frame=on_frame_cb,
        **kwargs)
    if isinstance(summary, dict) and summary.get("cancelled"):
        from core.registration import RegistrationCancelled
        raise RegistrationCancelled()
    return True
