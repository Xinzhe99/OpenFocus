"""Bounded, disk-backed hierarchical fusion of an ordered image stack."""
from constants import RESOURCE_PREFERENCE_DEFAULT
from contextlib import contextmanager
from dataclasses import dataclass
import math
import os
import tempfile

import numpy as np
from PIL import Image

from core import resource_policy
from core.frame_storage import require_disk_space, storage_directory
from core.fusion_color import FusionColorTransform, plan_fusion_colors
from core.image_loader import (RAW_FORMATS, _downscale_page, _pil_image_profile,
                               _pil_source_dtype, _tiff_page_profile, common_profile_values,
                               decode_image, tiff_source_pages)
from core.registration import RegistrationCancelled
from core.registration_errors import RejectedAlignmentFrame
from utils.image_utils import get_imwrite_params, imwrite_auto, read_image_exif

@contextmanager
def _grouped_scratch():
    from core import scratch_registry
    paths = []
    try:
        with tempfile.TemporaryDirectory(prefix='openfocus-grouped-', dir=storage_directory()) as directory:
            paths.append(directory)
            scratch_registry.register(directory)
            yield directory, paths
    finally:
        scratch_registry.forget([path for path in paths if not os.path.lexists(path)])

def _check_cancel(should_cancel):
    if should_cancel is not None and should_cancel():
        raise RegistrationCancelled()

def _finish_header(path, multipage, has_alpha, width, height, swap_wh):
    if multipage:
        raise ValueError(f"Grouped fusion does not support multipage files: {path}")
    if has_alpha:
        raise ValueError(f"Grouped fusion does not support alpha-channel inputs: {path}. Remove alpha or disable grouping")
    return (height, width) if swap_wh else (width, height)

def _header(path, color_inputs=None):
    def _finish(path, width, height, color_fn):
        if width <= 0 or height <= 0:
            raise ValueError(f"Invalid image dimensions: {path}")
        if color_inputs is not None:
            color_inputs[path] = color_fn()
        return width, height, os.path.getsize(path)

    extension = os.path.splitext(os.fspath(path))[1].lower()
    if extension in RAW_FORMATS:
        raise ValueError(f"Grouped fusion cannot safely size RAW input: {path}")
    try:
        if extension in ('.tif', '.tiff'):
            import tifffile
            with tifffile.TiffFile(path) as tif:
                if tif.is_dng:
                    raise ValueError(f"Grouped fusion cannot safely size RAW input: {path}")
                pages = tiff_source_pages(tif)
                entry = next(pages, None)
                _, page = entry if entry is not None else (None, None)
                tag = page.tags.get('Orientation') if page is not None else None
                width, height = _finish_header(
                    path, entry is None or next(pages, None) is not None, bool(page is not None and page.extrasamples),
                    page.imagewidth if page is not None else 0, page.imagelength if page is not None else 0,
                    tag is not None and int(tag.value) in (5, 6, 7, 8))
                return _finish(path, width, height, lambda: (
                    _ColorInput(np.dtype(page.dtype), page.samplesperpixel in (1, 2) and page.photometric in (0, 1)),
                    _tiff_page_profile(path, page)))
        with Image.open(path) as image:
            width, height = _finish_header(
                path, getattr(image, "n_frames", 1) != 1,
                'A' in image.getbands() or 'transparency' in image.info,
                *image.size, read_image_exif(image).get(274, 1) in (5, 6, 7, 8))
            return _finish(path, width, height, lambda: (
                _ColorInput(_pil_source_dtype(image), image.mode in ('1', 'L', 'I', 'I;16', 'I;16B', 'I;16L')),
                _pil_image_profile(path, image)))
    except ValueError:
        raise
    except Exception as exc:
        raise ValueError(f"Cannot inspect image header for grouped fusion: {path}") from exc

def inspect_grouped_inputs(paths, should_cancel=None):
    """Check grouped file restrictions before any fusion, including dry runs."""
    return _inspect_headers(paths, should_cancel)

def _inspect_headers(paths, should_cancel, color_inputs=None):
    headers = {}
    for path in paths:
        _check_cancel(should_cancel)
        if path not in headers:
            headers[path] = _header(path, color_inputs)
    if not headers:
        raise ValueError('Grouped fusion requires at least one input')
    if len({(width, height) for width, height, _ in headers.values()}) != 1:
        raise ValueError('Grouped fusion requires matching oriented image dimensions')
    return headers

@dataclass(frozen=True)
class _ColorInput:
    dtype: np.dtype
    grayscale: bool
    shape = (0, 0, 3)
    ndim = 3

@dataclass(frozen=True)
class _GroupedColors:
    headers: dict
    transforms: dict
    output_profile: bytes

def prepare_grouped_colors(paths, should_cancel=None):
    """Read group headers once and choose the color space for every original."""
    color_inputs = {}
    headers = _inspect_headers(map(os.fspath, paths), should_cancel, color_inputs)
    frames, profiles = zip(*color_inputs.values())
    if (plan := plan_fusion_colors(frames, profiles)) is None:
        return _GroupedColors(headers, {}, common_profile_values(profiles))
    transforms = {path: FusionColorTransform(profile, plan.output_profile)
                  for path, frame, profile in zip(headers, frames, plan.source_profiles)
                  if profile != plan.output_profile or frame.dtype != np.uint16}
    return _GroupedColors(headers, transforms, plan.output_profile)

def _windows(count, group_size, overlap):
    start = 0
    while start < count:
        end = min(start + group_size, count)
        yield start, end
        if end == count:
            break
        start += group_size - overlap

def grouped_fuse(paths, group_size, overlap, fuse_group, *, scale_factor=1.0,
                 thread_count=0, resource_preference=RESOURCE_PREFERENCE_DEFAULT, should_cancel=None,
                 progress=None, preprocess=None, color_preparation=None):
    """Fuse ordered files in bounded groups, returning a quantized BGR image."""
    paths = [os.fspath(path) for path in paths]
    if not paths:
        raise ValueError("Grouped fusion requires at least one input")
    if isinstance(group_size, bool) or not isinstance(group_size, int) or group_size < 2:
        raise ValueError("group_size must be an integer of at least 2")
    if isinstance(overlap, bool) or not isinstance(overlap, int) or not 0 <= overlap <= group_size - 2:
        raise ValueError("overlap must be between 0 and group_size - 2")
    if not math.isfinite(scale_factor) or not 0 < scale_factor <= 1:
        raise ValueError("scale_factor must be finite and in (0, 1]")
    if not callable(fuse_group):
        raise TypeError("fuse_group must be callable")
    if preprocess is not None and not callable(preprocess):
        raise TypeError("preprocess must be callable")
    from core.multi_focus_fusion import memory_budget_bytes

    _check_cancel(should_cancel)
    if color_preparation is None:
        color_preparation = prepare_grouped_colors(paths, should_cancel)
    if color_preparation.headers.keys() != set(paths):
        raise ValueError('Grouped color preparation does not match the input files')
    headers, transforms = color_preparation.headers.copy(), color_preparation.transforms
    width, height, _ = next(iter(headers.values()))
    width, height = int(width * scale_factor), int(height * scale_factor)
    if width < 1 or height < 1:
        raise ValueError('Grouped fusion scale produces an empty image')
    with _grouped_scratch() as (scratch, scratch_paths):
        current, stage = [(path, False, (0, 0, width, height)) for path in paths], 1
        while True:
            windows, next_round = list(_windows(len(current), group_size, overlap)), []
            for completed, (start, end) in enumerate(windows, 1):
                _check_cancel(should_cancel)
                group = current[start:end]
                if len(group) == 1 and len(current) > 1:
                    next_round.append(group[0])
                else:
                    dimensions = [headers[path] for path, _, _ in group]
                    max_pixels, encoded = max(w * h for w, h, _ in dimensions), max(s for _, _, s in dimensions)
                    group_bytes = sum((w * h if inter else int(w * scale_factor) * int(h * scale_factor)) * 6
                                      for (w, h, _), (_, inter, _) in zip(dimensions, group))
                    resource_policy.plan_execution(
                        resource_policy.Workload(algorithm='grouped_fusion',
                                                 fixed_bytes=group_bytes + max_pixels * 24 + encoded,
                                                 per_worker_bytes=0, outer_tasks=1),
                        preference=resource_preference, user_threads=thread_count,
                        ram_budget_override=memory_budget_bytes())
                    left, top = max(r[0] for _, _, r in group), max(r[1] for _, _, r in group)
                    right, bottom = min(r[2] for _, _, r in group), min(r[3] for _, _, r in group)
                    if left >= right or top >= bottom:
                        raise ValueError('Grouped registration has no common valid region; disable grouping or use better aligned inputs')
                    images = []
                    for path, intermediate, rect in group:
                        _check_cancel(should_cancel)
                        if (image := decode_image(path)) is None:
                            raise ValueError(f"Failed to decode image: {path}")
                        if not intermediate:
                            image = _downscale_page(image, scale_factor)
                            if preprocess is not None:
                                image = preprocess(image)
                        x, y, x1, y1 = rect
                        if image.shape[:2] != (y1 - y, x1 - x):
                            raise ValueError('Grouped input dimensions changed during processing')
                        image = image[top - y:bottom - y, left - x:right - x]
                        if not intermediate and transforms and (transform := transforms.get(path)) is not None:
                            image = transform(image, should_cancel=should_cancel)
                        if images and image.shape != images[0].shape:
                            raise ValueError("Grouped fusion requires matching image dimensions")
                        images.append(image)
                    _check_cancel(should_cancel)
                    from core.registration import grouped_crop_offsets
                    offsets = []
                    token = grouped_crop_offsets.set(offsets)
                    try:
                        result = images[0] if len(images) == 1 else fuse_group(images)
                    except RejectedAlignmentFrame as error:
                        error.source_name = os.path.basename(group[error.frame_index][0])
                        raise
                    finally:
                        grouped_crop_offsets.reset(token)
                    result_left, result_top, expected_width, expected_height = left, top, right - left, bottom - top
                    for x0, y0, x1, y1 in offsets:
                        if not (0 <= x0 < x1 <= expected_width and 0 <= y0 < y1 <= expected_height):
                            raise ValueError('Registration returned an invalid crop')
                        result_left, result_top = result_left + x0, result_top + y0
                        expected_width, expected_height = x1 - x0, y1 - y0
                    _check_cancel(should_cancel)
                    if (not isinstance(result, np.ndarray) or result.dtype not in (np.dtype('uint8'), np.dtype('uint16'))
                            or (any(im.dtype == np.uint16 for im in images) and result.dtype != np.uint16)
                            or result.shape[:2] != (expected_height, expected_width) or result.shape[2:] != images[0].shape[2:]):
                        raise ValueError('fuse_group must return a correctly sized uint8 or uint16 array')
                    if len(windows) == 1:
                        if progress is not None:
                            progress(stage, completed, len(windows))
                        _check_cancel(should_cancel)
                        return result
                    require_disk_space(result.nbytes + 65536, scratch)
                    output = os.path.join(scratch, f'openfocus-grouped-{stage}-{completed}.tif')
                    scratch_paths.append(output)
                    from core import scratch_registry
                    scratch_registry.register(output)
                    if not imwrite_auto(output, result, get_imwrite_params('.tif'), exif=b''):
                        raise OSError("Could not write grouped fusion scratch TIFF")
                    _check_cancel(should_cancel)
                    headers[output] = (result.shape[1], result.shape[0], os.path.getsize(output))
                    next_round.append((output, True, (result_left, result_top, result_left + expected_width, result_top + expected_height)))
                    del result, images, image
                if progress is not None:
                    progress(stage, completed, len(windows))
                _check_cancel(should_cancel)
            retained = {path for path, intermediate, _ in next_round if intermediate}
            for path, intermediate, _ in current:
                if intermediate and path not in retained:
                    os.remove(path)
            current, stage = next_round, stage + 1
