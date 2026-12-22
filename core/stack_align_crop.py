"""Align-and-crop and center-crop stack normalization for mixed-size stacks."""
from __future__ import annotations

from contextlib import nullcontext
from functools import partial
import numpy as np

from core._alignment_fingerprint import (
    _build_descriptor_source_fingerprint,
    _build_source_fingerprint,
)
from core._alignment_grid import gpu_params, map_coords
from core.openfocus_alignment import (
    AlignmentTransform,
    _alignment_geometry,
    _can_use_file_digest,
    _check_cancel,
    _first_valid_index,
    alignment_resolution_bytes,
    apply_alignment_region,
    estimate_alignment_plan,
)

ALIGN_CROP_DEFAULT_MAX_SHIFT = 0.25
ALIGN_CROP_DEFAULT_ROTATION = 0.0
ALIGN_CROP_DEFAULT_MAGNIFICATION = 5.0
ALIGN_CROP_DEFAULT_INTERPOLATION = "lanczos"


def center_crop_frames(frames):
    """Center-crop frames to the smallest shared (height, width) lazily."""
    from core import source_frames

    items = list(frames or ())
    if not items:
        return []
    height = min(int(f.shape[0]) for f in items)
    width = min(int(f.shape[1]) for f in items)
    return [
        f if f.shape[:2] == (height, width)
        else source_frames.crop_frame(f, (f.shape[1] - width) // 2, (f.shape[0] - height) // 2, width, height)
        for f in items
    ]


def _offset_f8(f8, ox_src: int, oy_src: int, ox_ref: int, oy_ref: int):
    if not (ox_src or oy_src or ox_ref or oy_ref):
        return tuple(float(v) for v in f8)
    tx, ty, cx, cy, rot, mx, my, one = (float(v) for v in f8)
    return (tx + ox_src, ty + oy_src, cx + ox_ref, cy + oy_ref, rot, mx, my, one)


def valid_bounds_in(transform: AlignmentTransform, canvas_h: int, canvas_w: int) -> tuple[int, int, int, int]:
    """Return half-open (left, top, right, bottom) valid crop in reference canvas coordinates."""
    src_h, src_w = transform.source.shape[:2]
    if transform.is_identity:
        w, h = min(canvas_w, src_w), min(canvas_h, src_h)
        return (0, 0, w, h) if w > 0 and h > 0 else (0, 0, 0, 0)
    fields = gpu_params(transform.f8)
    if transform.f8[4] == 0:
        left = _first_valid_index(canvas_w, lambda m: map_coords(fields, np.float32(m), np.float32(0))[0].item() < 0)
        right = _first_valid_index(canvas_w, lambda m: map_coords(fields, np.float32(m), np.float32(0))[0].item() < src_w)
        top = _first_valid_index(canvas_h, lambda m: map_coords(fields, np.float32(0), np.float32(m))[1].item() < 0)
        bottom = _first_valid_index(canvas_h, lambda m: map_coords(fields, np.float32(0), np.float32(m))[1].item() < src_h)
        return (left, top, right, bottom) if left < right and top < bottom else (0, 0, 0, 0)

    def valid(left, top, right, bottom):
        x = np.array([left, right - 1], np.float32)
        y = np.array([top, bottom - 1], np.float32)
        u, v = map_coords(fields, x[None, :], y[:, None])
        return bool(((u >= 0) & (u < src_w) & (v >= 0) & (v < src_h)).all())

    inset = _first_valid_index(
        (min(canvas_h, canvas_w) - 1) // 2,
        lambda ins: not (
            min(ins, canvas_w // 2) < canvas_w - min(ins, canvas_w // 2)
            and min(ins, canvas_h // 2) < canvas_h - min(ins, canvas_h // 2)
            and valid(min(ins, canvas_w // 2), min(ins, canvas_h // 2),
                      canvas_w - min(ins, canvas_w // 2), canvas_h - min(ins, canvas_h // 2))
        ),
    )
    left, top = min(inset, canvas_w // 2), min(inset, canvas_h // 2)
    return (
        (left, top, canvas_w - left, canvas_h - top)
        if left < canvas_w - left and top < canvas_h - top
        and valid(left, top, canvas_w - left, canvas_h - top)
        else (0, 0, 0, 0)
    )


def _source_identity(frame, should_cancel):
    from core.source_frames import resolve_frame

    if _can_use_file_digest(frame):
        return _build_descriptor_source_fingerprint(frame, include_context=True)
    image = frame if isinstance(frame, np.ndarray) else resolve_frame(frame, should_cancel=should_cancel)
    return _build_source_fingerprint(frame, image, should_cancel, include_context=True)


def _check_single_transparency(frame, should_cancel):
    from core.source_frames import resolve_frame

    if len(frame.shape) == 3 and frame.shape[2] == 4:
        from core.image_loader import UnsupportedTransparency, _has_transparency
        if _has_transparency(resolve_frame(frame, should_cancel=should_cancel)):
            raise UnsupportedTransparency("Registration of transparent images is unsupported")


def align_and_crop_stack(
    sources,
    *,
    max_shift_ratio: float = ALIGN_CROP_DEFAULT_MAX_SHIFT,
    rotation: float = ALIGN_CROP_DEFAULT_ROTATION,
    magnification: float = ALIGN_CROP_DEFAULT_MAGNIFICATION,
    interpolation: str = ALIGN_CROP_DEFAULT_INTERPOLATION,
    defer_warps: bool = True,
    should_cancel=None,
    progress_callback=None,
):
    """Align a stack (including mixed dimensions) and crop to the common valid region.

    Estimation runs on the shared centered window to avoid black-border bias, while
    warping and valid-region bounds use each frame's full native extent to preserve
    maximum field of view.
    """
    from core.frame_resolution_cache import ScopedCache, current as current_cache, within_retention_limit
    from core.frame_storage import store_frame
    from core.source_frames import crop_frame, process_frame, without_source_cache_growth

    items = list(sources or ())
    _check_cancel(should_cancel)
    if not items:
        return []
    if len(items) == 1:
        _check_single_transparency(items[0], should_cancel)
        return [items[0]]

    frame_shapes = [_alignment_geometry(frame)[0][:2] for frame in items]
    common_h = min(sh for sh, _ in frame_shapes)
    common_w = min(sw for _, sw in frame_shapes)
    mixed_sizes = len(set(frame_shapes)) > 1
    offsets = [((sw - common_w) // 2, (sh - common_h) // 2) for sh, sw in frame_shapes]

    if mixed_sizes:
        est_sources = [
            frame if (sh, sw) == (common_h, common_w)
            else crop_frame(frame, ox, oy, common_w, common_h, should_cancel=should_cancel, store_source=False)
            for frame, (sh, sw), (ox, oy) in zip(items, frame_shapes, offsets)
        ]
    else:
        est_sources = items

    cache = current_cache()
    large_stack = not within_retention_limit(items)
    cache_reads = cache.reuse_only() if large_stack and isinstance(cache, ScopedCache) else nullcontext()
    source_reads = without_source_cache_growth() if large_stack else nullcontext()

    with cache_reads, source_reads:
        plan = estimate_alignment_plan(
            est_sources,
            max_shift_ratio=max_shift_ratio,
            max_shift_x_ratio=max_shift_ratio,
            max_shift_y_ratio=max_shift_ratio,
            reference_frame=1,
            rotation=rotation,
            magnification=magnification,
            should_cancel=should_cancel,
            progress_callback=progress_callback,
            failure_policy="continue",
            auto_crop=True,
            interpolation=interpolation,
            compute_digest=False,
        )

    ref_idx = plan.reference_index
    ref_h, ref_w = frame_shapes[ref_idx]
    ref_ox, ref_oy = offsets[ref_idx]

    if mixed_sizes:
        full_transforms = []
        for idx, (source, tr, (ox, oy)) in enumerate(zip(items, plan.transforms, offsets)):
            _check_cancel(should_cancel)
            identity = _source_identity(source, should_cancel)
            full_transforms.append(AlignmentTransform(
                idx,
                _offset_f8(tr.f8, ox, oy, ref_ox, ref_oy),
                _offset_f8(tr.pair_f8, ox, oy, ref_ox, ref_oy),
                identity,
                tr.reference_index,
                tr.rounds,
                tr.failure,
            ))
    else:
        full_transforms = list(plan.transforms)

    bounds = [valid_bounds_in(t, ref_h, ref_w) for t in full_transforms]
    left = max(b[0] for b in bounds)
    top = max(b[1] for b in bounds)
    right = min(b[2] for b in bounds)
    bottom = min(b[3] for b in bounds)
    if top >= bottom or left >= right:
        raise ValueError("Registration transforms have no common valid crop")

    out_w, out_h = right - left, bottom - top
    canvas_shape = (ref_h, ref_w)
    result = []
    for source, transform in zip(items, full_transforms):
        _check_cancel(should_cancel)
        if defer_warps:
            out_shape = (out_h, out_w) if len(source.shape) == 2 else (out_h, out_w, source.shape[2])
            processor = partial(
                apply_alignment_region,
                transform=transform, x=left, y=top, width=out_w, height=out_h,
                should_cancel=None, interpolation=interpolation, canvas_shape=canvas_shape,
            )
            aligned = process_frame(
                source, processor, shape=out_shape, should_cancel=should_cancel,
                scratch_bytes=alignment_resolution_bytes(source),
            )
        else:
            aligned = store_frame(apply_alignment_region(
                source, transform, left, top, out_w, out_h,
                should_cancel=should_cancel, interpolation=interpolation, canvas_shape=canvas_shape,
            ))
        result.append(aligned)
    _check_cancel(should_cancel)
    return result
