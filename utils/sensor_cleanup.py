"""Opt-in sensor-coordinate defect correction and mild spatial denoising.

Defect masks are single-channel uint8/uint16 binary images. Zero means good;
1 or the dtype maximum means defective. At most 10% may be marked. A defect
is replaced by the per-channel median of the original, unmarked pixels in
its 3x3 neighborhood; alpha is never changed. Mask objects can be loaded once
and shared across all frames in a stack.

Denoising blends each color sample halfway toward a 3x3 Gaussian average only
when their difference is at most 4 (8-bit) or 1028 (16-bit) levels. Calculations
stay in the source's native intensity range, including 16-bit low-order bits.
"""
from dataclasses import dataclass, field
from functools import partial
from io import BytesIO
import os
import warnings

from PIL import Image

import cv2
import numpy as np

from core.registration import RegistrationCancelled
from utils.image_utils import read_image_exif

_AUTO_DEFECT_SAMPLES = 8
_DEFECT_TILE = 256
_DEFECT_BATCH = 4096
_SPARSE_DEFECT_LIMIT = 32768
_NEIGHBOR_OFFSETS = ((-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1),
                     (1, -1), (1, 0), (1, 1))
_NEIGHBORS = np.array([[1, 1, 1], [1, 0, 1], [1, 1, 1]], dtype=np.uint8)


class SensorCleanupCancelled(RegistrationCancelled):
    """Sensor cleanup was cancelled by its caller."""


def _check_cancel(callback):
    if callback is not None and callback():
        raise SensorCleanupCancelled()


def validate_sensor_source_orientation(paths, cancel_callback=None):
    """Require inspectable, sensor-oriented still images for defect masking.

    The image loader applies orientation transforms, so a sensor-coordinate
    mask cannot safely be applied when a source requests such a transform.
    """
    from core.image_loader import RAW_FORMATS

    guidance = ("Use sensor-oriented still images with neutral EXIF orientation "
                "and a mask made for those pixels, or disable the defect mask.")
    inspectable_formats = {'JPEG', 'PNG', 'TIFF', 'BMP', 'WEBP'}
    for path in paths:
        _check_cancel(cancel_callback)
        if os.path.splitext(os.fspath(path))[1].lower() in RAW_FORMATS:
            raise ValueError(f"Cannot use a sensor defect mask with RAW source {path}: "
                             f"the RAW decoder may orient pixels. {guidance}")
        try:
            with warnings.catch_warnings():
                warnings.simplefilter('error')
                with Image.open(path) as image:
                    if image.format not in inspectable_formats:
                        raise ValueError(f"unsupported image format {image.format}")
                    page = 0
                    while True:
                        _check_cancel(cancel_callback)
                        try:
                            image.seek(page)
                        except EOFError:
                            break
                        orientation = read_image_exif(image).get(274, 1)
                        if type(orientation) is not int or orientation != 1:
                            raise ValueError(f"EXIF orientation {orientation!r} on page {page + 1}")
                        if image.format != 'TIFF':
                            break
                        page += 1
        except SensorCleanupCancelled:
            raise
        except Exception as exc:
            raise ValueError(f"Cannot use a sensor defect mask with source {path}: "
                             f"orientation is non-neutral or cannot be inspected ({exc}). "
                             f"{guidance}") from exc
    _check_cancel(cancel_callback)


def _mask_decode_bytes(path, encoded=None):
    """Estimate encoded data and worst-case decoder buffers from the header."""
    try:
        encoded_bytes = os.path.getsize(path) if encoded is None else len(encoded)
        with Image.open(path if encoded is None else BytesIO(encoded)) as header:
            width, height = header.size
        if width <= 0 or height <= 0:
            raise ValueError("Invalid mask dimensions")
    except (OSError, ValueError, SyntaxError) as exc:
        raise ValueError(f"Cannot inspect sensor defect mask: {path}") from exc
    # OpenCV can decode four 16-bit channels even though validation later
    # rejects them; allow an additional decoder-sized working buffer.
    return encoded_bytes + width * height * 16


def _cleanup_temporary_bytes(image, sensor_denoise):
    height, width = image.shape[:2]
    tile_pixels = min(height, 256) * min(width, 256)
    # Nonzero coordinates and validation/selection arrays for a mask tile.
    temporary = tile_pixels * 20
    if sensor_denoise:
        halo_pixels = min(height, 258) * min(width, 258)
        # Float input, Gaussian result, arithmetic and selection buffers.
        temporary = max(temporary, halo_pixels * 32)
    return temporary


def require_sensor_cleanup_stack(images, defect_mask_path=None, sensor_denoise=False,
                                 *, disk_backed=False):
    """Admit cleaned copies, mask decode and peak per-image buffers."""
    if not defect_mask_path and not sensor_denoise:
        return
    from core.resource_policy import require_memory

    copies = (2 * max((image.nbytes for image in images), default=0) if disk_backed
              else sum(image.nbytes for image in images))
    temporary = max((_cleanup_temporary_bytes(image, sensor_denoise)
                     + (image.nbytes if sensor_denoise else 0)
                     for image in images), default=0)
    mask_bytes = (_mask_decode_bytes(defect_mask_path)
                  if defect_mask_path and not isinstance(defect_mask_path, SensorDefectMask)
                  else 0)
    require_memory(copies + temporary + mask_bytes)

@dataclass(frozen=True, eq=False)
class SensorDefectMask:
    """Validated sensor mask and its inspection metadata."""

    width: int
    height: int
    coverage: float
    _pixels: np.ndarray = field(repr=False)


@dataclass(frozen=True, eq=False)
class DefectRepairReport:
    """Exact repaired sites in the input grid, before alignment or ROI cropping."""

    width: int
    height: int
    count: int
    # Sparse native indices fit in the result message without a scratch file.
    site_indices: bytes = field(default=b'', repr=False)
    packed_mask: np.ndarray | None = field(default=None, repr=False)


def load_sensor_defect_mask(path, cancel_callback=None, *, encoded=None):
    """Decode and validate a binary mask once for reuse across a stack."""
    _check_cancel(cancel_callback)
    from core.resource_policy import require_memory
    require_memory(_mask_decode_bytes(path, encoded))
    _check_cancel(cancel_callback)
    if encoded is None:
        try:
            encoded = np.fromfile(path, dtype=np.uint8)
        except (OSError, ValueError) as exc:
            raise ValueError(f"Cannot read sensor defect mask: {path}") from exc
    else:
        encoded = np.frombuffer(encoded, dtype=np.uint8)
    _check_cancel(cancel_callback)
    mask = cv2.imdecode(encoded, cv2.IMREAD_UNCHANGED) if encoded.size else None
    del encoded
    if mask is None:
        raise ValueError(f"Cannot decode sensor defect mask: {path}")
    if mask.ndim != 2 or mask.dtype not in (np.uint8, np.uint16):
        raise ValueError("Sensor defect mask must be a single-channel 8-bit or 16-bit image")
    height, width = mask.shape
    if not height or not width:
        raise ValueError("Sensor defect mask is empty")
    maximum = np.iinfo(mask.dtype).max
    count = 0
    has_one = False
    has_max = False
    # Limit validation temporaries and provide cancellation points for large masks.
    for y in range(0, height, 256):
        for x in range(0, width, 256):
            _check_cancel(cancel_callback)
            tile = mask[y:y + 256, x:x + 256]
            if np.any((tile != 0) & (tile != 1) & (tile != maximum)):
                raise ValueError("Sensor defect mask must contain only binary values")
            has_one |= bool(np.any(tile == 1))
            has_max |= bool(np.any(tile == maximum))
            count += int(np.count_nonzero(tile))
    if has_one and has_max:
        raise ValueError("Sensor defect mask must use one nonzero binary value")
    coverage = count / (height * width)
    if coverage > 0.10:
        raise ValueError("Sensor defect mask covers more than 10% of the image")
    mask.flags.writeable = False
    return SensorDefectMask(width, height, coverage, mask)


def _sensor_channels(image):
    if image.dtype not in (np.uint8, np.uint16):
        raise ValueError("Sensor cleanup requires an 8-bit or 16-bit unsigned image")
    if (image.ndim not in (2, 3) or not image.shape[0] or not image.shape[1]
            or (image.ndim == 3 and image.shape[2] not in (1, 2, 3, 4))):
        raise ValueError("Sensor cleanup requires a nonempty grayscale, color, or alpha image")
    channels = image.shape[2] if image.ndim == 3 else 1
    return 1 if channels in (1, 2) else 3


def _find_persistent_defects(frames, should_cancel):
    """Find same-channel bright or dark outliers in every sampled frame."""
    from core.frame_storage import frame_region
    from core.resource_policy import require_memory
    from core.source_frames import frame_resolution_bytes, resolve_frame

    _check_cancel(should_cancel)
    if len(frames) < 2:
        return None
    height, width = frames[0].shape[:2]
    if height * width <= 1:
        return None
    if any(frame.shape[:2] != (height, width) for frame in frames):
        raise ValueError("Automatic defect repair requires frames with matching dimensions")
    sample_count = min(len(frames), _AUTO_DEFECT_SAMPLES)
    samples = [frames[i * (len(frames) - 1) // (sample_count - 1)] for i in range(sample_count)]
    color_channels = max(_sensor_channels(frame) for frame in samples)
    halo_pixels = min(height, _DEFECT_TILE + 2) * min(width, _DEFECT_TILE + 2)
    pixels = height * width
    sparse_bytes = 24 * min(pixels, _SPARSE_DEFECT_LIMIT) + 128 * min(pixels, _DEFECT_BATCH)
    require_memory(pixels + max(40 * halo_pixels, sparse_bytes)
                   + max(frame_resolution_bytes(frame) for frame in samples))
    # Track bright and dark outliers separately in each color channel. Once
    # sites are sparse, discard the bitmap and read only their neighborhoods.
    candidates = np.empty((height, width), np.uint8)
    sites = None
    for index, frame in enumerate(samples):
        _check_cancel(should_cancel)
        channels = _sensor_channels(frame)
        threshold = 32 if frame.dtype == np.uint8 else 32 * 257
        with frame_region(resolve_frame(frame, should_cancel=should_cancel)) as image:
            if image.ndim == 2:
                image = image[..., None]
            if sites is not None:
                _intersect_sites(sites, flags, image, channels, color_channels, threshold, should_cancel)
            else:
                _intersect_defects(candidates, image, channels, color_channels, threshold,
                                   should_cancel, seed=index == 0)
        del image
        if sites is not None:
            keep = flags != 0
            sites, flags = sites[keep], flags[keep]
            if not sites.size:
                return None
        else:
            count = np.count_nonzero(candidates)
            if not count:
                return None
            if count <= _SPARSE_DEFECT_LIMIT:
                sites = np.flatnonzero(candidates)
                flags = candidates.ravel()[sites]
                del candidates

    # Repair isolated sites only. A cluster can be real texture and does not
    # offer an independent neighborhood for the existing median correction.
    _check_cancel(should_cancel)
    if sites is not None:
        sites = _isolated_sites(sites, height, width, should_cancel)
        sites.flags.writeable = False
        return (sites, sites.size) if sites.size else None
    require_memory(candidates.nbytes)
    np.not_equal(candidates, 0, out=candidates)
    cv2.subtract(candidates, cv2.dilate(candidates, _NEIGHBORS), dst=candidates)
    _check_cancel(should_cancel)
    count = int(np.count_nonzero(candidates))
    if not count:
        return None
    candidates.flags.writeable = False
    return SensorDefectMask(width, height, count / (height * width), candidates), count


def _outlier_bits(hot, cold, channels, color_channels):
    flags = np.zeros(hot.shape[:-1], dtype=np.uint8)
    for channel in range(channels):
        flags |= np.left_shift(hot[..., channel], 2 * channel, dtype=np.uint8)
        flags |= np.left_shift(cold[..., channel], 2 * channel + 1, dtype=np.uint8)
    if channels == 1 and color_channels == 3:
        flags *= 0b010101  # Grayscale provides the same evidence for all channels.
    return flags


def _intersect_defects(candidates, image, channels, color_channels, threshold, should_cancel, *, seed):
    height, width = candidates.shape
    for y in range(0, height, _DEFECT_TILE):
        for x in range(0, width, _DEFECT_TILE):
            _check_cancel(should_cancel)
            bottom, right = min(y + _DEFECT_TILE, height), min(x + _DEFECT_TILE, width)
            active = candidates[y:bottom, x:right]
            if not seed and not active.any():
                continue
            top, left = max(0, y - 1), max(0, x - 1)
            rows = slice(y - top, bottom - top)
            cols = slice(x - left, right - left)
            tile = image[top:bottom + 1, left:right + 1]
            # Filter all channels together to avoid copying each color plane.
            above = cv2.dilate(tile, _NEIGHBORS).reshape(tile.shape)
            below = cv2.erode(tile, _NEIGHBORS).reshape(tile.shape)
            cv2.subtract(tile, above, dst=above)
            cv2.subtract(below, tile, dst=below)
            flags = _outlier_bits(above[rows, cols] >= threshold, below[rows, cols] >= threshold,
                                  channels, color_channels)
            if seed:
                active[:] = flags
            else:
                active &= flags


def _neighbor_sites(rows, cols, height, width):
    for dy, dx in _NEIGHBOR_OFFSETS:
        y, x = rows + dy, cols + dx
        valid = (y >= 0) & (y < height) & (x >= 0) & (x < width)
        np.clip(y, 0, height - 1, out=y)
        np.clip(x, 0, width - 1, out=x)
        yield y, x, valid


def _intersect_sites(sites, flags, image, channels, color_channels, threshold, should_cancel):
    height, width = image.shape[:2]
    for start in range(0, sites.size, _DEFECT_BATCH):
        _check_cancel(should_cancel)
        band = slice(start, start + _DEFECT_BATCH)
        rows, cols = np.divmod(sites[band], width)
        center = image[rows, cols, :channels]
        maximum = np.zeros_like(center)
        minimum = np.full_like(center, np.iinfo(image.dtype).max)
        for y, x, valid in _neighbor_sites(rows, cols, height, width):
            pixels = image[y, x, :channels]
            np.maximum(maximum, pixels, out=maximum, where=valid[:, None])
            np.minimum(minimum, pixels, out=minimum, where=valid[:, None])
        hot = np.subtract(center, maximum, dtype=np.int32) >= threshold
        cold = np.subtract(minimum, center, dtype=np.int32) >= threshold
        flags[band] &= _outlier_bits(hot, cold, channels, color_channels)


def _isolated_sites(sites, height, width, should_cancel):
    isolated = np.ones(sites.size, dtype=bool)
    for start in range(0, sites.size, _DEFECT_BATCH):
        _check_cancel(should_cancel)
        band = slice(start, start + _DEFECT_BATCH)
        rows, cols = np.divmod(sites[band], width)
        for y, x, valid in _neighbor_sites(rows, cols, height, width):
            adjacent = y * width + x
            pos = np.searchsorted(sites, adjacent)
            np.minimum(pos, sites.size - 1, out=pos)
            isolated[band] &= ~(valid & (sites[pos] == adjacent))
    return sites[isolated]


def _repair_isolated_sites(image, *, sites, should_cancel):
    _check_cancel(should_cancel)
    height, width = image.shape[:2]
    channels = _sensor_channels(image)
    result = image.copy()
    source = image[..., None] if image.ndim == 2 else image
    output = result[..., None] if image.ndim == 2 else result
    ceiling = np.iinfo(image.dtype).max
    for start in range(0, sites.size, _DEFECT_BATCH):
        _check_cancel(should_cancel)
        rows, cols = np.divmod(sites[start:start + _DEFECT_BATCH], width)
        neighbors = np.empty((rows.size, len(_NEIGHBOR_OFFSETS), channels), dtype=image.dtype)
        count = np.zeros(rows.size, dtype=np.intp)
        for index, (y, x, valid) in enumerate(_neighbor_sites(rows, cols, height, width)):
            pixels = source[y, x, :channels]
            neighbors[:, index] = np.where(valid[:, None], pixels, ceiling)
            count += valid
        # Invalid neighbors sort to the end, so edges use only in-bounds
        # samples. Adjacent defects were already excluded by detection.
        neighbors.sort(axis=1)
        indices = np.arange(rows.size, dtype=np.intp)
        lower = neighbors[indices, (count - 1) // 2].astype(np.float32)
        upper = neighbors[indices, count // 2]
        output[rows, cols, :channels] = np.rint((lower + upper) * 0.5)
    _check_cancel(should_cancel)
    return result


def repair_persistent_defects(frames, should_cancel=None, *, return_report=False):
    """Repair recurring defects, optionally returning the sites actually used."""
    found = _find_persistent_defects(frames, should_cancel)
    if found is None:
        if return_report:
            height, width = frames[0].shape[:2] if len(frames) else (0, 0)
            return frames, DefectRepairReport(width, height, 0)
        return frames
    defects, count = found
    from core.resource_policy import require_memory
    from core.source_frames import process_frame

    if isinstance(defects, SensorDefectMask):
        workspace = _cleanup_temporary_bytes(frames[0], False)
        repair = partial(cleanup_sensor_image, defect_mask_path=defects, cancel_callback=should_cancel)
    else:
        # One batch holds eight neighbors, coordinates and median scratch.
        workspace = min(defects.size, _DEFECT_BATCH) * 128
        repair = partial(_repair_isolated_sites, sites=defects, should_cancel=should_cancel)
    require_memory(max(frame.nbytes for frame in frames) + workspace)
    repaired = [process_frame(frame, repair, should_cancel=should_cancel,
                              scratch_bytes=frame.nbytes + workspace) for frame in frames]
    if not return_report:
        return repaired
    height, width = frames[0].shape[:2]
    if isinstance(defects, SensorDefectMask):
        require_memory((height * width + 7) // 8)
        packed = np.packbits(defects._pixels)
        packed.flags.writeable = False
        return repaired, DefectRepairReport(width, height, int(count), packed_mask=packed)
    return repaired, DefectRepairReport(width, height, int(count), site_indices=defects.tobytes())


def visualize_defect_map(report: DefectRepairReport) -> np.ndarray:
    """Return a grayscale map whose white centers identify exact repaired pixels."""
    from core.resource_policy import require_memory

    width, height = report.width, report.height
    pixels = width * height
    require_memory(pixels)
    if report.packed_mask is None:
        image = np.zeros((height, width), np.uint8)
        sites = np.frombuffer(report.site_indices, dtype=np.intp)
    else:
        image = np.unpackbits(report.packed_mask, count=pixels).reshape(height, width)
        if report.count > _SPARSE_DEFECT_LIMIT:
            # The high density is already visible at overview scale.
            image *= 255
            return image
        sites = np.flatnonzero(image)
        image.fill(0)
    radius = max(2, (max(width, height) + 799) // 800)
    for site in sites:
        y, x = divmod(int(site), width)
        cv2.drawMarker(image, (x, y), 144, cv2.MARKER_CROSS,
                       markerSize=2 * radius + 1, thickness=max(1, radius // 2))
    image.ravel()[sites] = 255
    return image


def cleanup_sensor_image(image, defect_mask_path=None, sensor_denoise=False,
                         cancel_callback=None):
    """Return a cleaned copy of an unsigned 8/16-bit image.

    ``defect_mask_path`` accepts a mask path or a previously loaded
    :class:`SensorDefectMask`. No processing returns the original image.
    ``cancel_callback``, when supplied, returns true to cancel processing.
    """
    _check_cancel(cancel_callback)
    if not defect_mask_path and not sensor_denoise:
        return image
    if not isinstance(image, np.ndarray):
        raise ValueError("Sensor cleanup requires an 8-bit or 16-bit unsigned image")
    color_channels = _sensor_channels(image)
    mask = (defect_mask_path if isinstance(defect_mask_path, SensorDefectMask)
            else load_sensor_defect_mask(defect_mask_path, cancel_callback)
            if defect_mask_path else None)
    height, width = image.shape[:2]
    if mask is not None and (mask.height, mask.width) != (height, width):
        raise ValueError("Sensor defect mask dimensions do not match the image")
    from core.resource_policy import require_memory
    require_memory(image.nbytes * (2 if sensor_denoise else 1)
                   + _cleanup_temporary_bytes(image, sensor_denoise))
    _check_cancel(cancel_callback)
    result = image.copy()
    # Alpha is preserved because sensor correction only writes color channels.
    source = image[..., None] if image.ndim == 2 else image
    output = result[..., None] if image.ndim == 2 else result
    if mask is not None:
        pixels = mask._pixels
        for y in range(0, height, 256):
            for x in range(0, width, 256):
                _check_cancel(cancel_callback)
                ys, xs = np.nonzero(pixels[y:y + 256, x:x + 256])
                for index, (dy, dx) in enumerate(zip(ys, xs)):
                    if index % 256 == 0:
                        _check_cancel(cancel_callback)
                    row, col = y + int(dy), x + int(dx)
                    y0, y1 = max(0, row - 1), min(height, row + 2)
                    x0, x1 = max(0, col - 1), min(width, col + 2)
                    good = pixels[y0:y1, x0:x1] == 0
                    if not np.any(good):
                        raise ValueError("A sensor defect has no unmasked neighbor in its 3x3 neighborhood")
                    neighbors = source[y0:y1, x0:x1, :color_channels][good]
                    output[row, col, :color_channels] = np.rint(np.median(neighbors, axis=0)).astype(image.dtype)
    if sensor_denoise:
        # Tiles have a one-pixel halo, making their Gaussian result identical
        # to a full-image filter without full-image floating-point buffers.
        threshold = 4 if image.dtype == np.uint8 else 1028
        denoise_source = result.copy()
        denoise_source = denoise_source[..., None] if image.ndim == 2 else denoise_source
        for y in range(0, height, 256):
            for x in range(0, width, 256):
                _check_cancel(cancel_callback)
                y1, x1 = min(y + 256, height), min(x + 256, width)
                top, left = max(y - 1, 0), max(x - 1, 0)
                bottom, right = min(y1 + 1, height), min(x1 + 1, width)
                for channel in range(color_channels):
                    tile = denoise_source[top:bottom, left:right, channel].astype(np.float32)
                    blurred = cv2.GaussianBlur(tile, (3, 3), 0)
                    region = tile[y - top:y1 - top, x - left:x1 - left]
                    average = blurred[y - top:y1 - top, x - left:x1 - left]
                    blended = np.where(np.abs(region - average) <= threshold,
                                       (region + average) * 0.5, region)
                    output[y:y1, x:x1, channel] = np.rint(blended).astype(image.dtype)
    _check_cancel(cancel_callback)
    return result
