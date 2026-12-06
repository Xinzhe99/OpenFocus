"""
图像栈加载器模块
负责从文件夹中加载图像栈并生成缩略图
"""

import os
import math
import mmap
import cv2
import numpy as np
from dataclasses import dataclass, field
from datetime import datetime
from typing import List, Tuple, Optional, Dict, Any

try:
    from PIL import Image as PILImage, ImageOps
    PIL_AVAILABLE = True
except ImportError:
    PIL_AVAILABLE = False

try:
    from pillow_heif import register_heif_opener
    register_heif_opener()
    HEIF_AVAILABLE = True
except ImportError:
    HEIF_AVAILABLE = False

try:
    import rawpy  # optional: camera RAW via LibRaw
    RAWPY_AVAILABLE = True
except ImportError:
    RAWPY_AVAILABLE = False

from utils.image_utils import (SourceExifTooLarge, _sanitize_exif, export_exif,
                               read_image_exif, to_display_uint8)
from utils.logging_setup import get_logger
from utils.sorting import natural_sort_key

logger = get_logger(__name__)

# LibRaw recognizes file contents, not extensions. This shared allow-list
# controls folder, drag-and-drop and CLI discovery; camera and compression
# support still depends on the installed LibRaw version.
RAW_FORMATS = {'.3fr', '.arw', '.bay', '.cap', '.cr2', '.cr3', '.crw',
               '.dc2', '.dcr', '.dng', '.erf', '.fff', '.iiq', '.k25',
               '.kc2', '.kdc', '.mdc', '.mef', '.mos', '.mrw', '.nef',
               '.nrw', '.orf', '.pef', '.raf', '.raw', '.rdc', '.rw2',
               '.rwl', '.srf', '.sr2', '.srw', '.sti', '.x3f'}

from core.frame_storage import store_frame


_JPEG_EXTENSIONS = ('.jpg', '.jpeg', '.jpe', '.jfif')


def is_scaled_jpeg(path, scale_factor):
    """Whether ``decode_image`` reduces this file by ``scale_factor`` itself.

    A caller that resizes after decoding must skip a JPEG that was loaded at
    a reducing scale, exactly as it skips a RAW developed at the load scale.
    """
    return 0 < scale_factor < 1 and os.path.splitext(path)[1].lower() in _JPEG_EXTENSIONS


def _is_dng_tiff(path):
    """DNG may have a TIFF extension and a thumbnail as its first IFD."""
    if os.path.splitext(path)[1].lower() not in ('.tif', '.tiff'):
        return False
    try:
        import tifffile
        with tifffile.TiffFile(path) as tif:
            return bool(tif.is_dng)
    except (OSError, ValueError, tifffile.TiffFileError):
        return False

def is_raw_source(path):
    """Recognize camera RAW extensions and TIFF containers marked as DNG."""
    return (os.path.splitext(os.fspath(path))[1].lower() in RAW_FORMATS
            or _is_dng_tiff(path))

def tiff_source_pages(tif):
    """Yield physical IFD indices and full-resolution image pages."""
    return ((index, page) for index, page in enumerate(tif.pages)
            if not getattr(page, 'is_reduced', False))


def source_dimensions(path, page=None):
    """Read a still image or TIFF page's dimensions before allocating pixels."""
    extension = os.path.splitext(os.fspath(path))[1].lower()
    if is_raw_source(path):
        if not RAWPY_AVAILABLE:
            raise ValueError('Camera RAW support is unavailable (rawpy/LibRaw).')
        from core.raw_develop import load_raw_develop_settings, open_raw_with_dng_fallback
        with open_raw_with_dng_fallback(path, load_raw_develop_settings(), rawpy_module=rawpy) as (raw, _opened):
            return raw.sizes.width, raw.sizes.height
    if extension in ('.tif', '.tiff'):
        import tifffile
        with tifffile.TiffFile(path) as tif:
            entry = (next(tiff_source_pages(tif))[1] if page is None else tif.pages[page])
            validate_tiff_page(path, entry)
            return entry.imagewidth, entry.imagelength
    if not PIL_AVAILABLE:
        raise ValueError('Image header support is unavailable (Pillow).')
    with PILImage.open(path) as image:
        validate_pil_header(path, image)
        return image.size

def admit_image_decode(path, *, user_limit=None):
    """Reserve encoded and decoded working space before reading image pixels."""
    from core.resource_policy import raw_decode_bytes, raw_sensor_shape, require_memory

    file_size = os.path.getsize(path)
    if is_raw_source(path):
        if not RAWPY_AVAILABLE:
            raise ValueError('Camera RAW support is unavailable (rawpy/LibRaw).')
        require_memory(file_size, user_limit=user_limit)
        with rawpy.RawPy() as raw:
            raw.open_file(os.fspath(path))
            sizes = raw.sizes
            sensor_height, sensor_width = raw_sensor_shape(sizes)
            output_bytes = max(1, int(sizes.width)) * max(1, int(sizes.height)) * 6
        require_memory(
            raw_decode_bytes(sensor_width, sensor_height, output_bytes, file_size),
            user_limit=user_limit,
        )
        return
    encoded_bytes = file_size * 2
    require_memory(encoded_bytes, user_limit=user_limit)
    width, height = source_dimensions(path)
    require_memory(width * height * 32 + encoded_bytes, user_limit=user_limit)



def linear_raw_metadata_matches(first, second):
    """Whether two camera-linear sources share the same calibration."""
    return (first.camera_make == second.camera_make
            and first.camera_model == second.camera_model
            and first.profile_tags == second.profile_tags
            and np.allclose(first.color_matrix, second.color_matrix, rtol=1e-5, atol=1e-7)
            and np.allclose(first.as_shot_neutral, second.as_shot_neutral,
                            rtol=1e-5, atol=1e-7))


def _consistent_px_size_um(values):
    """One physical pixel size shared by every frame, or None.

    A missing frame or a disagreement means the stack cannot claim a single
    calibration: propagating the first frame's value would silently mislabel
    every figure made from the others.
    """
    if not values:
        return None
    first = values[0]
    if first is None or not math.isfinite(first) or first <= 0:
        return None
    for value in values[1:]:
        if (value is None or not math.isfinite(value)
                or not math.isclose(float(value), float(first),
                                    rel_tol=1e-6, abs_tol=1e-9)):
            return None
    return float(first)


class UnsupportedTransparency(ValueError):
    """The source cannot be processed without losing transparency."""


class UnsupportedDepth(ValueError):
    """A display source has samples outside the supported uint8/uint16 domain."""


class UnsupportedColorSpace(ValueError):
    """A source cannot be converted to RGB without guessing its color layout."""


def _validate_depth(path, dtype):
    dtype = np.dtype(dtype)
    if dtype.kind != 'u' or dtype.itemsize not in (1, 2):
        raise UnsupportedDepth(
            f"Unsupported input depth: {path} (dtype={dtype}). "
            "Convert this image to unsigned 8-bit or 16-bit RGB; samples are not scaled automatically.")


def _cmyk_profiles(path, profile):
    """Validate a CMYK source profile and its usable CMYK -> sRGB transform."""
    from io import BytesIO
    from PIL import ImageCms
    from utils.image_utils import srgb_icc_profile

    try:
        destination = ImageCms.ImageCmsProfile(BytesIO(srgb_icc_profile()))
        if not profile:
            return None, destination
        if (not isinstance(profile, bytes) or len(profile) < 128
                or profile[16:20] != b'CMYK' or profile[36:40] != b'acsp'
                or int.from_bytes(profile[:4], 'big') != len(profile)):
            raise ValueError('expected an embedded CMYK ICC profile')
        source = ImageCms.ImageCmsProfile(BytesIO(profile))
        transform = ImageCms.buildTransformFromOpenProfiles(source, destination, 'CMYK', 'RGB')
        return transform, destination
    except (OSError, ValueError, TypeError, ImageCms.PyCMSError) as exc:
        raise UnsupportedColorSpace(f"Invalid or incompatible CMYK ICC profile: {path}: {exc}") from exc


def cmyk_to_bgr(image, path, profile=b''):
    """Convert uint8 CMYK samples, using embedded ICC or Pillow's standard conversion.

    Without an ICC profile Pillow uses its documented CMYK -> RGB decoder
    conversion. The returned pixels are attributed to sRGB by _read_icc_profile.
    TIFF callers supply an in-memory CMYK image; Pillow never decodes TIFF pixels.
    """
    from PIL import ImageCms

    if image.mode != 'CMYK':
        raise UnsupportedColorSpace(f"Expected CMYK samples: {path} (mode={image.mode})")
    transform, _destination = _cmyk_profiles(path, profile)
    rgb = ImageCms.applyTransform(image, transform) if transform is not None else image.convert('RGB')
    return cv2.cvtColor(np.asarray(rgb), cv2.COLOR_RGB2BGR)


def _pil_source_dtype(image):
    """Return the decoder's sample dtype from a still-open Pillow header."""
    if image.format == 'PNG':
        # Pillow reports RGB16 PNG as RGB8. Read IHDR on this same handle.
        stream = image.fp
        position = stream.tell()
        try:
            stream.seek(24)
            return np.dtype(np.uint16 if stream.read(1) == b'\x10' else np.uint8)
        finally:
            stream.seek(position)
    return np.dtype(np.uint16 if image.mode in ('I', 'I;16', 'I;16B', 'I;16L') else np.uint8)


def validate_pil_header(path, image, *, stream=None):
    """Reject unsupported display sample types and CMYK profiles without decoding."""
    if image.mode == 'F':
        _validate_depth(path, np.float32)
    if image.mode == 'I':
        # Pillow exposes unsigned 16-bit PNG grayscale as mode I on some versions.
        if stream is None:
            with open(path, 'rb') as source:
                header = source.read(26)
        else:
            position = stream.tell()
            try:
                stream.seek(0)
                header = stream.read(26)
            finally:
                stream.seek(position)
        if not (header[:8] == b'\x89PNG\r\n\x1a\n' and len(header) == 26 and header[24] == 16):
            _validate_depth(path, np.int32)
    if image.mode == 'CMYK':
        _cmyk_profiles(path, image.info.get('icc_profile', b''))


def tiff_palette_bgr(page, indices):
    """Look up BGR samples at the output depth used by this indexed page."""
    colors = page.colormap[::-1].T
    # Some writers store 8-bit values in the TIFF's 16-bit ColorMap slots.
    if indices.dtype == np.uint8:
        colors = (colors if colors.max() < 256 else colors >> 8).astype(np.uint8)
    return np.ascontiguousarray(colors)[indices]


def decode_indexed_tiff_page(page):
    indices = page.asarray(out='memmap' if page.is_memmappable else None, maxworkers=1)
    return _orient_tiff_pixels(page, tiff_palette_bgr(page, indices))


def _orient_tiff_pixels(page, image):
    tag = page.tags.get('Orientation')
    transform = _EXIF_TRANSFORMS.get(int(tag.value)) if tag is not None else None
    return np.ascontiguousarray(transform(image)) if transform is not None else image


# Rows exchanged at once while turning stored RGB samples into BGR in place.
_TIFF_SWAP_BAND_BYTES = 4 << 20
# OpenCV enforces these defaults before allocating a decoded image.
_OPENCV_DECODE_MAX_DIMENSION = 1 << 20
_OPENCV_DECODE_MAX_PIXELS = 1 << 30
_OPENCV_DECODE_LIMIT_OVERRIDES = (
    'OPENCV_IO_MAX_IMAGE_WIDTH', 'OPENCV_IO_MAX_IMAGE_HEIGHT', 'OPENCV_IO_MAX_IMAGE_PIXELS',
)


def _within_opencv_decode_limits(width, height):
    return (min(width, height) > 0 and max(width, height) <= _OPENCV_DECODE_MAX_DIMENSION
            and width * height <= _OPENCV_DECODE_MAX_PIXELS
            and not any(name in os.environ for name in _OPENCV_DECODE_LIMIT_OVERRIDES))


def _stored_tiff_layout(page):
    """Where a TIFF page's stored samples are, or None when OpenCV must decode it.

    Admits an uncompressed, unpredicted page of uint8 or uint16 samples in
    contiguous gray or RGB strips that follow each other in the file in row
    order, each holding whole rows, with no extra sample, reversed fill order
    or orientation transform. OpenCV returns such a page as stored, with red
    and blue exchanged for RGB. The result is (offset, shape, dtype, rgb).
    """
    photometric = int(page.photometric)
    rgb = photometric == 2
    orientation = page.tags.get('Orientation')
    if (int(page.compression) != 1 or int(page.predictor) != 1 or page.is_tiled
            or int(page.planarconfig) != 1 or int(page.fillorder) != 1
            or page.extrasamples or photometric not in (1, 2)
            or page.samplesperpixel != (3 if rgb else 1)
            or page.dtype.kind != 'u' or page.dtype.itemsize not in (1, 2)
            or page.bitspersample != page.dtype.itemsize * 8
            or (orientation is not None and int(orientation.value) != 1)):
        return None
    rows, width, per_strip = int(page.imagelength), int(page.imagewidth), int(page.rowsperstrip)
    row_bytes = width * page.samplesperpixel * page.dtype.itemsize
    shape = (rows, width, 3) if rgb else (rows, width)
    if (per_strip < 1 or tuple(page.shape) != shape
            or not _within_opencv_decode_limits(width, rows)
            or (rgb and row_bytes > _TIFF_SWAP_BAND_BYTES)):
        return None

    offsets, counts = page.dataoffsets, page.databytecounts
    strip_count = (rows + per_strip - 1) // per_strip
    if len(offsets) != strip_count or len(counts) != strip_count or offsets[0] <= 0:
        return None
    first_offset = offset = int(offsets[0])
    for index, (start, size) in enumerate(zip(offsets, counts)):
        strip_rows = min(per_strip, rows - index * per_strip)
        if start != offset or size != row_bytes * strip_rows:
            return None
        offset += size
    return first_offset, shape, page.dtype.newbyteorder(page.parent.byteorder), rgb


def _exchange_red_blue(image):
    """Turn stored RGB samples into BGR in place with bounded scratch."""
    if image.size == 0:
        return
    if (image.dtype == np.uint16 and image.ndim == 3 and image.shape[2] == 3
            and image.flags.c_contiguous and image.flags.aligned and image.flags.writeable):
        from core._native import load_native
        swap = getattr(load_native(), 'of_align_swap_bgr_inplace_rows', None)
        if swap is not None:
            swap(image, 0, image.shape[0])
            return
    rows = max(1, _TIFF_SWAP_BAND_BYTES // (image.shape[1] * 3 * image.dtype.itemsize))
    band = np.empty((min(rows, image.shape[0]),) + image.shape[1:], image.dtype)
    for start in range(0, image.shape[0], rows):
        stop = min(image.shape[0], start + rows)
        cv2.cvtColor(image[start:stop], cv2.COLOR_RGB2BGR, dst=band[:stop - start])
        np.copyto(image[start:stop], band[:stop - start])


def _read_stored_tiff_page(stream, layout):
    """Read a plain uncompressed TIFF page's samples in one pass.

    Returns None when the file ends before the page's last strip, so that the
    decoder reports the truncated page.
    """
    offset, shape, dtype, rgb = layout
    if offset + math.prod(shape) * dtype.itemsize > stream.size:
        return None
    image = np.empty(shape, dtype.newbyteorder('='))
    view = memoryview(image).cast('B')
    stream.seek(offset)
    done = 0
    while done < view.nbytes:
        got = stream.readinto(view[done:])
        if not got:
            return None
        done += got
    if not dtype.isnative:
        image = image.view(dtype).byteswap(inplace=True).view(dtype.newbyteorder('='))
    if rgb:
        _exchange_red_blue(image)
    return image


def validate_tiff_page(path, page):
    """Validate display TIFF metadata only; return whether samples are CMYK.

    Call only after RAW/DNG dispatch: camera-linear metadata has its own domain.
    CMYK TIFF is limited to unsigned 8-bit contiguous four-ink samples with a
    tifffile decoder available for its lossless compression. No 16-bit CMYK
    conversion is attempted because Pillow/ImageCms would discard precision.
    """
    _validate_depth(path, page.dtype)
    if int(page.photometric) == 3:
        cmap = page.tags.get('ColorMap')
        if (page.samplesperpixel != 1 or not 1 <= page.bitspersample <= 16
                or cmap is None or cmap.count != 3 * (1 << page.bitspersample)
                or int(cmap.dtype) != 3):
            raise UnsupportedColorSpace(f"Invalid indexed TIFF color map or sample layout: {path}")
        return False
    if int(page.photometric) != 5:
        return False
    import tifffile

    def tag_value(name, default):
        tag = page.tags.get(name)
        return tag.value if tag is not None else default

    if (np.dtype(page.dtype).itemsize != 1 or page.bitspersample != 8
            or page.samplesperpixel != 4 or int(page.planarconfig) != 1
            or page.extrasamples or tag_value('InkSet', 1) != 1
            or tag_value('NumberOfInks', 4) != 4 or int(page.predictor) not in (1, 2)):
        raise UnsupportedColorSpace(
            f"Unsupported CMYK TIFF layout: {path} (dtype={page.dtype}, "
            f"bits={page.bitspersample}, samples={page.samplesperpixel}, "
            f"planar={page.planarconfig}). Convert to 8-bit or 16-bit RGB TIFF.")
    compression = int(page.compression)
    try:
        if compression not in (1, 5, 8, 32946, 32773):
            raise ValueError('only supported lossless CMYK codecs are accepted')
        tifffile.TIFF.DECOMPRESSORS[compression]
    except (KeyError, ImportError, ValueError) as exc:
        raise UnsupportedColorSpace(
            f"Unsupported CMYK TIFF compression: {path} ({page.compression}). "
            "Convert to uncompressed RGB TIFF or install the required TIFF codec.") from exc
    _cmyk_profiles(path, tag_value('InterColorProfile', b''))
    return True


def _decode_strips_parallel(page, maxworkers):
    """Decode a page's contiguous lossless strips in parallel, exactly as tifffile would.

    tifffile schedules every strip as one pool task, which costs more than a
    short strip decodes. Fewer tasks that each own a run of strips keep the
    imagecodecs decoders busy instead. Strips stored back to back, the layout
    libtiff and tifffile write, are read one run at a time inside those tasks.
    Returns None for anything this does not cover, leaving the page to tifffile.
    """
    try:
        return _decode_strip_runs(page, maxworkers)
    except Exception:
        # Anything unexpected, including a damaged strip, belongs to the
        # reference decoders, which decide what the caller is told.
        return None


def _contiguous_strip_runs(handle, offsets, counts, limit):
    """Group strips stored back to back in strip order into runs of at most
    ``limit`` bytes, as ``(first, last, offset, bytecount)``. None when the
    strips are not stored that way or lie outside the file.
    """
    if hasattr(offsets, 'tolist'):
        offsets, counts = offsets.tolist(), counts.tolist()
    size = handle.size
    runs = []
    first = start = end = 0
    for index, offset in enumerate(offsets):
        count = counts[index]
        if offset <= 0 or count <= 0 or offset + count > size or (index and offset != end):
            return None
        if not index:
            start = offset
        end = offset + count
        if end - start >= limit:
            runs.append((first, index + 1, start, end - start))
            first, start = index + 1, end
    if first < len(offsets):
        runs.append((first, len(offsets), start, end - start))
    return runs


def _decode_strip_runs(page, maxworkers):
    import threading
    from concurrent.futures import ThreadPoolExecutor
    import tifffile

    predictor = int(page.predictor)
    dtype = page.dtype
    if predictor not in (1, 2) or dtype not in (np.uint8, np.uint16):
        return None
    try:
        decompress = tifffile.TIFF.DECOMPRESSORS[int(page.compression)]
        unpredict = None if predictor == 1 else tifffile.TIFF.UNPREDICTORS[predictor]
    except (KeyError, ImportError, NotImplementedError):
        return None
    rows, width, samples = int(page.imagelength), int(page.imagewidth), int(page.samplesperpixel)
    per_strip = int(page.rowsperstrip)
    strips = len(page.dataoffsets)
    workers = max(1, min(int(maxworkers or 1), strips, os.cpu_count() or 1))
    if workers < 2:
        return None
    handle = page.parent.filehandle
    counts = page.databytecounts
    image = np.empty((rows, width, samples), dtype)
    stored = dtype.newbyteorder(page.parent.byteorder)
    itemsize = dtype.itemsize

    # A page in the host's byte order decodes straight into its rows.
    direct = stored == dtype

    def decode(block, first, last, segments):
        flat = block.reshape(-1)
        if direct:
            target = flat.view(np.uint8)
            position = 0
        for index in range(first, last):
            count = min(per_strip, rows - index * per_strip) * width * samples
            if direct:
                target_row = target[position * itemsize:(position + count) * itemsize]
                decoded = decompress(segments[index - first], out=target_row)
                short = decoded.size < count * itemsize
                position += count
            else:
                decoded = np.frombuffer(decompress(segments[index - first], out=count * itemsize), stored)
                short = decoded.size < count
            if short:
                raise ValueError(f'strip {index} is shorter than its rows')
            if not direct:
                flat[:count] = decoded[:count]
                flat = flat[count:]
        if unpredict is not None:
            # Horizontal differencing is independent per row, so one run of
            # strips is undone exactly as each strip would be on its own.
            unpredict(block, axis=-2, out=block)

    runs = _contiguous_strip_runs(
        handle, page.dataoffsets, counts,
        max(1 << 18, -(-int(sum(counts)) // (workers * 4))))
    # tifffile leaves its file handle unlocked. One reader at a time keeps
    # every seek and read pair together while the other workers decode.
    read_lock = threading.Lock()
    with ThreadPoolExecutor(workers) as pool:
        if runs:
            def decode_run(run):
                first, last, offset, bytecount = run
                with read_lock:
                    handle.seek(offset)
                    data = handle.read(bytecount)
                if len(data) != bytecount:
                    raise ValueError(f'{bytecount - len(data)} bytes of TIFF strips are missing')
                view = memoryview(data)
                segments, position = [], 0
                for index in range(first, last):
                    start, position = position, position + int(counts[index])
                    segments.append(view[start:position])
                decode(image[first * per_strip:min(rows, last * per_strip)], first, last, segments)

            list(pool.map(decode_run, runs))
        else:
            # Strips stored in another order keep tifffile's reader, which
            # returns each segment in file order beside its strip index.
            stored_segments = [None] * strips
            for data, index in handle.read_segments(
                    page.dataoffsets, counts, lock=handle.lock, flat=True):
                stored_segments[index] = data
            step = -(-strips // workers)
            list(pool.map(
                lambda start: decode(image[start * per_strip:min(rows, (start + step) * per_strip)],
                                     start, min(start + step, strips),
                                     stored_segments[start:start + step]),
                range(0, strips, step)))
    return image.reshape(rows, width) if samples == 1 else image


def _parallel_strip_page(page, size):
    """Whether a page's complete lossless gray or RGB strips decode in parallel.

    ``size`` is the size of the file; every strip must lie inside it.
    """
    photometric = int(page.photometric)
    rows, width = page.imagelength, page.imagewidth
    offsets, counts = page.dataoffsets, page.databytecounts
    if (page.is_tiled or int(page.compression) not in (5, 8, 32946, 32773)
            or int(page.planarconfig) != 1 or int(page.fillorder) != 1
            or photometric not in (1, 2) or page.samplesperpixel != (3 if photometric == 2 else 1)
            or page.extrasamples
            or page.dtype not in (np.uint8, np.uint16) or page.bitspersample != page.dtype.itemsize * 8
            or rows * width < 1_000_000 or not _within_opencv_decode_limits(width, rows)
            or page.rowsperstrip < 1):
        return False
    strips = (rows + page.rowsperstrip - 1) // page.rowsperstrip
    return not (strips < 4 or len(offsets) != strips or len(counts) != strips or any(
        offset <= 0 or count <= 0 or offset + count > size for offset, count in zip(offsets, counts)))


# Slack for the band of decoded rows exchanged at once when stored RGB
# becomes BGR.
TIFF_STRIP_DECODE_MARGIN_BYTES = 8 * 1024 ** 2


def strip_tiff_page_bytes(page, size):
    """Compressed bytes of a page the parallel strip decoder reads, else 0.

    Such a page resolves within twice its decoded size plus these bytes: the
    page, the strips in flight and the compressed runs being read. The decoder
    must return the page as stored, so its orientation is unchanged.
    """
    orientation = page.tags.get('Orientation')
    if ((orientation is not None and int(orientation.value) != 1)
            or not _parallel_strip_page(page, size)):
        return 0
    return int(sum(page.databytecounts))


def _decode_compressed_tiff_page(tif, page, maxworkers):
    """Decode complete, lossless grayscale or RGB strips with bounded workers."""
    photometric = int(page.photometric)
    channels = 3 if photometric == 2 else 1
    rows, width = page.imagelength, page.imagewidth
    if not _parallel_strip_page(page, tif.filehandle.size):
        return None

    if maxworkers is None:
        from utils.platform_utils import physical_core_count

        maxworkers = min(_MAX_DECODE_WORKERS, physical_core_count())

    try:
        image = _decode_strips_parallel(page, maxworkers)
        if image is None:
            image = page.asarray(maxworkers=maxworkers)
    except (KeyError, ImportError, OSError, RuntimeError, ValueError):
        return None
    shape = (rows, width, 3) if channels == 3 else (rows, width)
    if image.shape != shape or image.dtype != page.dtype or not image.dtype.isnative:
        return None
    if channels == 3:
        _exchange_red_blue(image)
    return _orient_tiff_pixels(page, image)


def decode_tiff_page(path, page_index=None, *, preserve_grayscale=False, maxworkers=None):
    """Decode a validated display TIFF page, applying its orientation exactly once."""
    import tifffile

    with tifffile.TiffFile(path) as tif:
        if page_index is None:
            page_index, page = next(tiff_source_pages(tif))
        else:
            page = tif.pages[page_index]
        cmyk = validate_tiff_page(path, page)
        if int(page.photometric) == 3:
            return decode_indexed_tiff_page(page)
        if cmyk:
            samples = page.asarray(maxworkers=maxworkers)
            _validate_depth(path, samples.dtype)
            if samples.dtype != np.uint8 or samples.shape != (page.imagelength, page.imagewidth, 4):
                raise UnsupportedColorSpace(f"Unexpected CMYK TIFF decoded layout: {path}: {samples.shape}/{samples.dtype}")
            profile_tag = page.tags.get('InterColorProfile')
            image = cmyk_to_bgr(PILImage.fromarray(samples, 'CMYK'), path,
                                profile_tag.value if profile_tag is not None else b'')
            return _orient_tiff_pixels(page, image)
        if page.samplesperpixel == 2:
            # Gray with alpha. OpenCV would drop the alpha and reduce 16-bit
            # samples to 8 bits, so prove the page opaque and keep its gray.
            try:
                samples = page.asarray(maxworkers=maxworkers)
            except (ImportError, ValueError) as exc:
                raise UnsupportedTransparency('TIFF alpha cannot be validated without a TIFF codec') from exc
            if page.planarconfig == 2:
                gray, alpha = samples[0], samples[1]
            else:
                gray, alpha = samples[..., 0], samples[..., 1]
            if np.min(alpha) != np.iinfo(samples.dtype).max:
                raise UnsupportedTransparency(f"Transparent TIFF pages are unsupported: {path}")
            del samples, alpha
            gray = np.ascontiguousarray(gray)
            _validate_depth(path, gray.dtype)
            if int(page.photometric) == 0:
                gray = np.iinfo(gray.dtype).max - gray
            image = gray if preserve_grayscale else cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
            return _orient_tiff_pixels(page, image)
        stored = _stored_tiff_layout(page) if page_index >= 0 else None
        # Read from the same file handle used to inspect the strip layout.
        image = _read_stored_tiff_page(tif.filehandle, stored) if stored is not None else None
        if image is None and page_index >= 0:
            image = _decode_compressed_tiff_page(tif, page, maxworkers)
    if image is None:
        data = np.memmap(path, dtype=np.uint8, mode='r')
        success, decoded = cv2.imdecodemulti(data, flags=cv2.IMREAD_UNCHANGED,
                                            range=(page_index, page_index + 1))
        if not success or len(decoded) != 1:
            raise ValueError(f"Could not decode TIFF page {page_index + 1}: {path}")
        image = decoded[0]
    _validate_depth(path, image.dtype)
    if _has_transparency(image):
        raise UnsupportedTransparency(f"Transparent TIFF pages are unsupported: {path}")
    if image.ndim == 2:
        return image if preserve_grayscale else cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    if image.ndim == 3 and image.shape[2] == 4:
        return cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)
    return image

def _png_gray_key(data) -> Optional[int]:
    """Return a grayscale PNG's tRNS key in decoded sample units, or None.

    OpenCV decodes such a PNG to one channel and drops the key, which the
    scan and the preview honour. Samples below 8 bits are decoded scaled to
    the full 8-bit range, so the key is scaled the same way.
    """
    header = bytes(data[:33])
    if len(header) < 33 or header[:8] != b'\x89PNG\r\n\x1a\n' or header[12:16] != b'IHDR':
        return None
    bits, colour_type = header[24], header[25]
    if colour_type != 0 or bits not in (1, 2, 4, 8, 16):
        return None
    offset = 8
    while offset + 8 <= len(data):
        length = int.from_bytes(bytes(data[offset:offset + 4]), 'big')
        kind = bytes(data[offset + 4:offset + 8])
        if kind == b'tRNS':
            if length != 2 or offset + 10 > len(data):
                return None
            key = int.from_bytes(bytes(data[offset + 8:offset + 10]), 'big')
            top = (1 << bits) - 1
            if key > top:
                return None
            return key if bits >= 8 else key * (255 // top)
        if kind in (b'IDAT', b'IEND'):
            return None
        offset += 12 + length
    return None


def _apply_png_gray_key(data, gray: np.ndarray) -> np.ndarray:
    """Give a keyed grayscale PNG its alpha; unkeyed pixels keep the gray array."""
    key = _png_gray_key(data)
    if key is None:
        return gray
    hidden = gray == key
    if not hidden.any():
        return gray
    image = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGRA)
    image[:, :, 3][hidden] = 0
    return image


def _has_transparency(image: np.ndarray) -> bool:
    from core.source_frames import SourceFrame
    if isinstance(image, SourceFrame):
        # Metadata checks must never decode alpha pixels on the GUI thread.
        return image.ndim == 3 and image.shape[2] == 4
    if image.ndim != 3 or image.shape[2] != 4:
        return False
    return (image.dtype not in (np.uint8, np.uint16)
            or (image.size > 0 and np.min(image[:, :, 3]) != np.iinfo(image.dtype).max))

def rgb_to_bgr(rgb: np.ndarray) -> np.ndarray:
    """Reverse the channel order of decoded RGB samples into a new BGR array.

    OpenCV swaps three 8/16-bit channels several times faster than copying a
    reversed NumPy view and returns the same pixels. Any other layout keeps
    the plain copy.
    """
    if rgb.ndim == 3 and rgb.shape[2] == 3 and rgb.dtype in (np.uint8, np.uint16):
        return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    return np.ascontiguousarray(rgb[:, :, ::-1])


def _raw_half_size(raw, scale_factor: float) -> bool:
    """Whether LibRaw can combine each Bayer block itself for this load.

    At half scale or less every 2x2 sensor block ends up inside one output
    pixel, so interpolating the missing colours at full resolution first only
    costs time. Other mosaics and non-mosaic RAW keep the full decode, as does
    the camera-linear loader.
    """
    if not 0 < scale_factor <= 0.5:
        return False
    if (raw.raw_type != rawpy.RawType.Flat or raw.num_colors != 3
            or np.shape(raw.raw_pattern) != (2, 2)):
        return False
    # The block on an odd edge is incomplete and decodes with a colour
    # missing, which would tint the last row or column.
    return raw.sizes.width % 2 == 0 and raw.sizes.height % 2 == 0


def _read_raw(path: str, scale_factor: float = 1.0, *, settings=None,
              should_cancel=None, select_pixels=None) -> Optional[np.ndarray]:
    """Camera RAW -> 16-bit BGR using active or explicit ``RawDevelopSettings``.

    ``select_pixels`` may extract an owned patch from the oriented decode
    before channel conversion. Full-frame callers use the owned decode in place.

    By default, auto-brightening is off so LibRaw's per-image auto exposure
    does not brighten defocused frames in a focus stack differently.
    Orientation is applied by LibRaw itself.
    """
    if not RAWPY_AVAILABLE:
        return None
    from core.raw_develop import (
        RawDevelopSettings,
        _check_develop_cancel,
        build_rawpy_postprocess_kwargs,
        load_raw_develop_settings,
        open_raw_with_dng_fallback,
    )
    from core.resource_policy import ResourceLimitError, raw_sensor_shape, raw_decode_bytes, require_memory
    from utils.performance_profile import current as current_profile
    profile = current_profile()
    cfg = (
        settings.normalized()
        if isinstance(settings, RawDevelopSettings)
        else load_raw_develop_settings()
    )
    try:
        # Opening a pathname lets LibRaw read directly; rawpy.imread(file)
        # first copies the entire encoded RAW into a Python bytes object.
        with open_raw_with_dng_fallback(
            path, cfg, rawpy_module=rawpy, should_cancel=should_cancel,
        ) as (raw, opened_path):
            sizes = raw.sizes
            sensor_height, sensor_width = raw_sensor_shape(sizes)
            width, height = sizes.width, sizes.height
            aspect = float(sizes.pixel_aspect)
            if aspect < 1:
                height = round(height / aspect)
            elif aspect > 1:
                width = round(width * aspect)
            if sizes.flip in (4, 5, 6, 7):
                width, height = height, width
            output_scale = scale_factor if 0 < scale_factor < 1 else 1
            output = max(1, int(width * output_scale)) * max(1, int(height * output_scale)) * 6
            require_memory(raw_decode_bytes(sensor_width, sensor_height, output, os.path.getsize(opened_path)))
            _check_develop_cancel(should_cancel)
            with profile.stage('raw.unpack'):
                raw.unpack()
            _check_develop_cancel(should_cancel)
            half_size = _raw_half_size(raw, scale_factor)
            cam_wb = getattr(raw, "camera_whitebalance", None) if cfg.wb_mode == "custom" else None
            post_kwargs = build_rawpy_postprocess_kwargs(
                cfg, bps=16, half_size=half_size, camera_wb=cam_wb, rawpy_module=rawpy
            )
            with profile.stage('raw.postprocess'):
                rgb = raw.postprocess(**post_kwargs)
        _check_develop_cancel(should_cancel)
        # Resize while still RGB to avoid a second full-size channel-swapped
        # copy. INTER_AREA treats each channel independently, so the result
        # is identical to resizing BGR after conversion.
        if not half_size:
            rgb = _downscale_page(rgb, scale_factor)
        else:
            # The size a scaled full decode has, so that a frame keeps its
            # dimensions whichever route decoded it.
            target = max(1, int(width * scale_factor)), max(1, int(height * scale_factor))
            if (rgb.shape[1], rgb.shape[0]) != target:
                rgb = cv2.resize(rgb, target, interpolation=cv2.INTER_AREA)
        if select_pixels is not None:
            rgb = select_pixels(rgb)
        # Swap channels in place on the owned buffer to avoid a second full-size
        # 16-bit allocation after LibRaw closes.
        if rgb.ndim == 2:
            return cv2.cvtColor(rgb, cv2.COLOR_GRAY2BGR)
        if rgb.ndim == 3 and rgb.shape[2] == 1:
            return cv2.cvtColor(rgb[:, :, 0], cv2.COLOR_GRAY2BGR)
        if (rgb.ndim == 3 and rgb.shape[2] == 3
                and rgb.dtype in (np.uint8, np.uint16)
                and rgb.flags.c_contiguous and rgb.flags.writeable):
            _exchange_red_blue(rgb)
            return rgb
        return rgb_to_bgr(rgb)
    except (InterruptedError, ResourceLimitError):
        raise
    except Exception as exc:
        from utils.linear_dng import develop_linear, is_dng_file, load_linear_raw
        if is_dng_file(path):
            try:
                linear_bgr, meta = load_linear_raw(
                    path, scale_factor=scale_factor, develop_settings=cfg, should_cancel=should_cancel,
                )
                if select_pixels is not None:
                    linear_bgr = select_pixels(linear_bgr)
                return develop_linear(linear_bgr, meta, develop_settings=cfg, should_cancel=should_cancel)
            except (InterruptedError, ResourceLimitError):
                raise
            except Exception as dng_exc:
                if isinstance(exc, (rawpy.LibRawFileUnsupportedError, rawpy.LibRawDataError)):
                    logger.warning('Unsupported compressed or unreadable DNG %s: %s', path, exc)
                    raise ValueError(
                        f"Unsupported compressed or unreadable DNG ({path}): {exc}"
                    ) from exc
                logger.warning('Failed to read DNG %s: %s', path, dng_exc)
        return None


def _decode_jpeg_bgr_into(path, encoded_bytes, destination):
    """Decode a sequential RGB JPEG directly into packed caller-owned BGR pixels."""
    try:
        import imagecodecs
        bgr = imagecodecs.JPEG8.CS.EXT_BGR
    except (ImportError, AttributeError):
        return False
    with open(path, 'rb') as stream:
        if os.fstat(stream.fileno()).st_size != encoded_bytes:
            raise OSError(f'Source changed while decoding; reopen the stack: {path}')
        with mmap.mmap(stream.fileno(), 0, access=mmap.ACCESS_READ) as data:
            try:
                decoded = imagecodecs.jpeg8_decode(data, outcolorspace=bgr, out=destination)
            except (ValueError, TypeError, RuntimeError):
                return False
    return (decoded is not None and decoded.shape == destination.shape
            and decoded.dtype == destination.dtype
            and decoded.ctypes.data == destination.ctypes.data)


def _decode_png_fast(path: str, raw_bytes: bytes, *, allow_transparent_png: bool,
                     preserve_grayscale: bool) -> Optional[np.ndarray]:
    """Decode standard 8/16-bit PNG via imagecodecs without opening Pillow twice."""
    if (len(raw_bytes) < 33 or raw_bytes[:8] != b'\x89PNG\r\n\x1a\n'
            or raw_bytes[12:16] != b'IHDR'):
        return None
    bit_depth = raw_bytes[24]
    color_type = raw_bytes[25]
    if bit_depth not in (8, 16) or color_type not in (0, 2, 4, 6):
        return None
    try:
        import imagecodecs
    except ImportError:
        return None
    decoder = getattr(imagecodecs, 'spng_decode' if bit_depth == 8 else 'png_decode', None)
    if decoder is None:
        return None
    try:
        decoded = decoder(raw_bytes)
    except Exception:
        return None
    if decoded is None or decoded.dtype.type not in (np.uint8, np.uint16):
        return None
    if not decoded.dtype.isnative:
        decoded = np.ascontiguousarray(decoded, dtype=decoded.dtype.newbyteorder('='))
    if _has_transparency(decoded):
        if allow_transparent_png:
            return cv2.cvtColor(decoded, cv2.COLOR_RGBA2BGRA)
        raise UnsupportedTransparency(
            f"Transparent input is unsupported here: {path}. "
            "Matching rectangular PNG transparency is supported in the desktop and CLI workflows; see the manual.")
    if decoded.ndim == 2:
        img = decoded if preserve_grayscale else cv2.cvtColor(decoded, cv2.COLOR_GRAY2BGR)
    elif decoded.ndim == 3 and decoded.shape[2] == 3:
        img = cv2.cvtColor(decoded, cv2.COLOR_RGB2BGR)
    elif decoded.ndim == 3 and decoded.shape[2] == 4:
        img = cv2.cvtColor(decoded, cv2.COLOR_RGBA2BGR)
    else:
        return None
    return img


def decode_image(path: str, *, allow_transparent_png: bool = False,
                 preserve_grayscale: bool = False, scale_factor: float = 1.0,
                 area_resizer=None, raw_develop_settings=None) -> Optional[np.ndarray]:
    """Decode an oriented still image, rejecting unsupported transparency.

    Only RAW and JPEG apply ``scale_factor``; ``is_scaled_jpeg`` tells a
    caller that the JPEG it gets back needs no further resize. A JPEG is
    decoded at full size, then area-resized (by ``area_resizer`` when it
    accepts the image) before its EXIF orientation, so the rotation moves
    only the reduced pixels. Other formats are returned at full size.
    """
    ext = os.path.splitext(path)[1].lower()
    if is_raw_source(path):
        if raw_develop_settings is None:
            return _read_raw(path, scale_factor)
        return _read_raw(path, scale_factor, settings=raw_develop_settings)
    if ext in ('.tif', '.tiff'):
        return decode_tiff_page(path, preserve_grayscale=preserve_grayscale)
    jpeg_scale = scale_factor if is_scaled_jpeg(path, scale_factor) else 1.0
    jpeg_mode = None
    png_fast = False
    orientation = 1
    raw_bytes = None
    single_open = PIL_AVAILABLE and (ext in _JPEG_EXTENSIONS or ext == '.png')
    if single_open:
        with open(path, 'rb') as fh:
            with PILImage.open(fh) as header:
                validate_pil_header(path, header, stream=fh)
                if ext in _JPEG_EXTENSIONS and header.format == 'JPEG':
                    jpeg_mode = header.mode
                    jpeg_size = header.size
                try:
                    orientation = int(read_image_exif(header).get(274, 1))
                except SourceExifTooLarge:
                    raise
                except Exception:
                    pass
                if header.mode == 'CMYK':
                    image = cmyk_to_bgr(header, path, header.info.get('icc_profile', b''))
                    return _apply_orientation_value(_downscale_page(image, jpeg_scale, area_resizer), orientation)
                # Color-key transparency follows OpenCV's existing PNG semantics.
                png_fast = (ext == '.png' and header.format == 'PNG'
                            and 'transparency' not in header.info
                            and _within_opencv_decode_limits(*header.size))
            fh.seek(0)
            raw_bytes = fh.read()
    elif PIL_AVAILABLE:
        with PILImage.open(path) as header:
            validate_pil_header(path, header)
            if ext == '.webp':
                try:
                    orientation = int(read_image_exif(header).get(274, 1))
                except SourceExifTooLarge:
                    raise
                except Exception:
                    pass
            if header.mode == 'CMYK':
                image = cmyk_to_bgr(header, path, header.info.get('icc_profile', b''))
                return _apply_orientation_value(_downscale_page(image, jpeg_scale, area_resizer), orientation)
    if raw_bytes is not None:
        img = None
        if png_fast:
            img = _decode_png_fast(path, raw_bytes, allow_transparent_png=allow_transparent_png,
                                   preserve_grayscale=preserve_grayscale)
        elif jpeg_mode is not None:
            try:
                import imagecodecs

                if jpeg_mode == 'L':
                    img = imagecodecs.jpeg8_decode(raw_bytes, outcolorspace='GRAY')
                    if img is not None and img.ndim == 2 and not preserve_grayscale:
                        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
                else:
                    # Use the decoder's explicit extension enum. Older wheels
                    # without it retain the portable RGB conversion path.
                    colors = getattr(imagecodecs.JPEG8, 'CS', None)
                    bgr = getattr(colors, 'EXT_BGR', None) if jpeg_mode == 'RGB' else None
                    img = imagecodecs.jpeg8_decode(raw_bytes, outcolorspace=bgr if bgr is not None else 'RGB')
                    if img is not None and img.ndim == 3 and img.shape[2] == 3:
                        if bgr is None:
                            img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
                    elif img is not None and img.ndim == 2 and not preserve_grayscale:
                        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
                    else:
                        img = None
            except Exception:
                img = None
        if img is not None:
            del raw_bytes
            _validate_depth(path, img.dtype)
            return _apply_orientation_value(_downscale_page(img, jpeg_scale, area_resizer), orientation)
        data = np.frombuffer(raw_bytes, dtype=np.uint8)
    else:
        data = np.fromfile(path, dtype=np.uint8)
    unchanged = cv2.imdecode(data, cv2.IMREAD_UNCHANGED)
    if unchanged is not None:
        _validate_depth(path, unchanged.dtype)
        if ext == '.png' and unchanged.ndim == 2:
            unchanged = _apply_png_gray_key(data, unchanged)
    if unchanged is not None and _has_transparency(unchanged):
        if allow_transparent_png and ext == '.png':
            return _apply_orientation_value(unchanged, orientation)
        raise UnsupportedTransparency(
            f"Transparent input is unsupported here: {path}. "
            "Matching rectangular PNG transparency is supported in the desktop and CLI workflows; see the manual.")
    # Preserve unsigned sample precision; unsupported depths never reach a color conversion.
    img = None
    if (unchanged is not None and unchanged.dtype in (np.uint8, np.uint16)
            and ext in ('.png', '.jpg', '.jpeg', '.jpe', '.jfif', '.bmp', '.webp', '.tif', '.tiff')):
        if unchanged.ndim == 2:
            img = unchanged if preserve_grayscale else cv2.cvtColor(unchanged, cv2.COLOR_GRAY2BGR)
        elif unchanged.ndim == 3 and unchanged.shape[2] == 3:
            img = unchanged
        elif unchanged.ndim == 3 and unchanged.shape[2] == 4:
            img = cv2.cvtColor(unchanged, cv2.COLOR_BGRA2BGR)
    if img is None:
        img = cv2.imdecode(data, cv2.IMREAD_ANYDEPTH | cv2.IMREAD_COLOR
                           | cv2.IMREAD_IGNORE_ORIENTATION)
    if img is None:
        if jpeg_mode in ('L', 'RGB'):
            # Pillow can hold its own decoded pixels and RGB conversion
            # alongside a NumPy copy. Admit this separately from libjpeg.
            del unchanged, data, raw_bytes
            from core.resource_policy import require_memory
            width, height = jpeg_size
            require_memory(16 * width * height + 128 * width + 128 * 1024)
        # OpenCV ships no HEIC/HEIF decoder: fall back to Pillow
        img = _read_via_pil(path)
    if img is not None:
        _validate_depth(path, img.dtype)
        img = _downscale_page(img, jpeg_scale, area_resizer)
        img = _apply_orientation_value(img, orientation)
    return img


# TIFF-structured RAW variants: byte-order mark + magic other than 42 (plus BigTIFF).
_RAW_TIFF_MAGICS = {
    b"II*\x00", b"MM\x00*", b"IIRO", b"IIRS", b"MMOR", b"IIU\x00",
    b"II+\x00", b"MM\x00+",
}


_EXIF_SNAPSHOT_LIMIT = 16 * 1024 * 1024


class _ExifReadLimit(Exception):
    """Stop Pillow's IFD parser, which treats OSError as a missing tag."""

    def __init__(self, size):
        self.size = size


class _BoundedExifReader:
    """Bound the total metadata read while Pillow traverses an IFD and its children."""

    def __init__(self, stream):
        self.stream = stream
        self.remaining = _EXIF_SNAPSHOT_LIMIT

    def read(self, size=-1):
        if size < 0:
            raise OSError('Unbounded EXIF read')
        if size > self.remaining:
            raise _ExifReadLimit(_EXIF_SNAPSHOT_LIMIT - self.remaining + size)
        data = self.stream.read(size)
        self.remaining -= len(data)
        return data

    def seek(self, *args):
        return self.stream.seek(*args)

    def tell(self):
        return self.stream.tell()


def _read_raw_exif_bytes(path: str) -> bytes:
    """Read export-safe EXIF from a camera RAW without reading its pixels."""
    from utils.raw_exif import read_container_raw_exif, read_tiff_raw_exif_from_stream

    with open(path, "rb") as fh:
        magic = fh.read(4)
        if magic in _RAW_TIFF_MAGICS:
            try:
                return read_tiff_raw_exif_from_stream(fh, magic)
            except Exception:
                return b""
    if len(magic) == 4 and os.path.isfile(path):
        try:
            return read_container_raw_exif(path, magic)
        except Exception:
            return b""
    return b""


def _exif_bytes_from_image(image, *, pre_exif=None) -> bytes:
    """Read EXIF from the active image page without loading pixels."""
    try:
        raw = image.info.get('exif', b'') or b''
        if raw and image.format != 'TIFF':
            return raw
        exif = pre_exif if pre_exif is not None else read_image_exif(image)
        if not len(exif):
            return b''
        safe = export_exif(exif.tobytes())
        return safe.tobytes() if safe is not None else b''
    except Exception:
        return b''


def _tiff_page_exif(tif, page, path):
    # Read the IFD directly even when Pillow has no decoder for the pixel layout.
    src = PILImage.Exif()
    src.endian = tif.byteorder
    src.bigtiff = tif.is_bigtiff
    try:
        src.load_from_fp(_BoundedExifReader(tif.filehandle), page.offset)
        clean = _sanitize_exif(src)
    except _ExifReadLimit as exc:
        raise SourceExifTooLarge(path, exc.size, _EXIF_SNAPSHOT_LIMIT) from exc
    return clean.tobytes() if clean is not None else b''


def _read_exif_bytes(path: str, page: Optional[int] = None) -> bytes:
    """Read export-safe metadata from one physical page."""
    if not PIL_AVAILABLE:
        return b''
    try:
        ext = os.path.splitext(path)[1].lower()
        if is_raw_source(path):
            return _read_raw_exif_bytes(path)
        if ext in ('.tif', '.tiff'):
            import tifffile
            with tifffile.TiffFile(path) as tif:
                entry = next(tiff_source_pages(tif))[1] if page is None else tif.pages[page]
                return _tiff_page_exif(tif, entry, path)
        if ext not in ('.jpg', '.jpeg', '.jpe', '.jfif', '.png', '.webp'):
            return b''
        with PILImage.open(path) as image:
            return _exif_bytes_from_image(image)
    except SourceExifTooLarge:
        raise
    except Exception:
        return b''


def _read_safe_exif(path: str, page: Optional[int] = None) -> bytes:
    """Read and sanitize a bounded EXIF snapshot for one source page."""
    raw = _read_exif_bytes(path) if page is None else _read_exif_bytes(path, page)
    return _safe_exif_bytes(path, raw)


def _safe_exif_bytes(path, raw):
    raw = raw or b''
    if not raw:
        return b""
    try:
        cleaned = export_exif(raw)
        data = cleaned.tobytes() if cleaned is not None else b""
    except Exception:
        # A malformed block is retained for the writer to reject explicitly;
        # do not turn it into an empty metadata result.
        data = raw
    if len(data) > _EXIF_SNAPSHOT_LIMIT:
        raise SourceExifTooLarge(path, len(data), _EXIF_SNAPSHOT_LIMIT)
    return data


def _display_profile(path, profile, cmyk):
    """Validate an embedded profile against the output pixel representation."""
    if not cmyk and not (isinstance(profile, bytes) and len(profile) >= 128
                         and profile[16:20] == b'RGB ' and profile[36:40] == b'acsp'
                         and int.from_bytes(profile[:4], 'big') == len(profile)):
        return b''
    from io import BytesIO
    try:
        from PIL import ImageCms
    except ImportError:
        return b''
    try:
        if cmyk:
            from utils.image_utils import srgb_icc_profile
            _cmyk_profiles(path, profile)
            return srgb_icc_profile()
        ImageCms.ImageCmsProfile(BytesIO(profile))
        return profile
    except UnsupportedColorSpace:
        raise
    except (OSError, ValueError, TypeError, EOFError, ImageCms.PyCMSError):
        return b''


def _tiff_page_profile(path, page, *, cache=None):
    tag = page.tags.get('InterColorProfile')
    embedded = tag.value if tag is not None else b''
    cmyk = int(page.photometric) == 5
    if not embedded and not cmyk:
        return b''
    if cache is None or not isinstance(embedded, bytes):
        return _display_profile(path, embedded, cmyk)
    key = (embedded, cmyk)
    if key not in cache:
        cache[key] = _display_profile(path, embedded, cmyk)
    return cache[key]


def _pil_image_profile(path, image):
    return _display_profile(path, image.info.get('icc_profile', b''), image.mode == 'CMYK')


def _raw_output_icc_profile(output_color: Optional[str] = None) -> bytes:
    """Return the ICC profile matching ``RawDevelopSettings.output_color``."""
    from functools import lru_cache
    if output_color is None:
        from core.raw_develop import load_raw_develop_settings
        output_color = load_raw_develop_settings().output_color
    key = str(output_color or "srgb").strip().lower()

    @lru_cache(maxsize=8)
    def _build(color_key: str) -> bytes:
        if color_key == "srgb":
            from utils.image_utils import srgb_icc_profile
            return srgb_icc_profile()
        try:
            import imagecodecs
            if color_key == "adobe":
                return bytes(imagecodecs.cms_profile("adobergb"))
            if color_key == "prophoto":
                return bytes(imagecodecs.cms_profile(
                    "rgb",
                    whitepoint=(0.3457, 0.3585),
                    primaries=(0.7347, 0.2653, 0.1596, 0.8404, 0.0366, 0.0001),
                    gamma=1.8,
                ))
            if color_key == "wide":
                return bytes(imagecodecs.cms_profile(
                    "rgb",
                    whitepoint=(0.3457, 0.3585),
                    primaries=(0.735, 0.265, 0.115, 0.826, 0.157, 0.018),
                    gamma=2.2,
                ))
        except Exception:
            return b""
        return b""

    return _build(key)


def _read_icc_profile(path: str, page: Optional[int] = None) -> bytes:
    """Read one physical page, or the common profile of a TIFF container."""
    if not PIL_AVAILABLE:
        return b''
    if is_raw_source(path):
        return _raw_output_icc_profile()
    try:
        if os.path.splitext(path)[1].lower() in ('.tif', '.tiff'):
            import tifffile
            with tifffile.TiffFile(path) as tif:
                if page is not None:
                    return _tiff_page_profile(path, tif.pages[page])
                return common_profile_values(_tiff_page_profile(path, entry)
                                             for _, entry in tiff_source_pages(tif))
        with PILImage.open(path) as image:
            return _pil_image_profile(path, image)
    except UnsupportedColorSpace:
        raise
    except (OSError, ValueError, TypeError, EOFError):
        return b''


def _frame_metadata(path, frames, should_cancel):
    """Snapshot active TIFF pages in one forward traversal."""
    if not PIL_AVAILABLE or is_raw_source(path) or os.path.splitext(path)[1].lower() not in ('.tif', '.tiff'):
        exif = _read_safe_exif(path)
        profile = _read_icc_profile(path)
        return [(exif, profile) for _ in frames]
    import tifffile
    result = []
    try:
        with tifffile.TiffFile(path) as tif:
            for frame in frames:
                if should_cancel():
                    raise _DecodeCancelled()
                try:
                    page = tif.pages[frame.page]
                    raw = _tiff_page_exif(tif, page, path)
                    profile = _tiff_page_profile(path, page)
                except (SourceExifTooLarge, UnsupportedColorSpace):
                    raise
                except (OSError, ValueError, TypeError, EOFError):
                    raw, profile = b'', b''
                result.append((_safe_exif_bytes(path, raw), profile))
    except SourceExifTooLarge:
        raise
    except (OSError, EOFError):
        return [(b'', b'') for _ in frames]
    return result


def _pil_metadata_from_image(path: str, image, *, pre_exif=None) -> Tuple[bytes, bytes]:
    """Extract sanitized EXIF and ICC profile from an already-opened Pillow image."""
    if not PIL_AVAILABLE:
        return b'', b''
    ext = os.path.splitext(path)[1].lower()
    raw_exif = (_exif_bytes_from_image(image, pre_exif=pre_exif)
                if ext in ('.jpg', '.jpeg', '.jpe', '.jfif', '.png', '.webp') else b'')
    safe_exif = _safe_exif_bytes(path, raw_exif)
    try:
        profile = _pil_image_profile(path, image)
    except UnsupportedColorSpace:
        raise
    except (OSError, ValueError, TypeError, EOFError):
        profile = b''
    return safe_exif, profile


def common_profile_values(profiles) -> bytes:
    """Return a profile only if every supplied frame has the same profile."""
    common = None
    for profile in profiles:
        if not profile or (common is not None and profile != common):
            return b""
        common = profile
    return common or b""


def common_icc_profile(paths) -> bytes:
    """Return the common RGB profile only when every source has the same one."""
    return common_profile_values(_read_icc_profile(path) for path in dict.fromkeys(paths))


def stack_icc_profile(window, indices=None) -> bytes:
    """Get cached provenance for the selected frames without reading files."""
    profiles = getattr(window, "image_icc_profiles", ()) or ()
    count = len(getattr(window, "raw_images", ()) or ())
    if len(profiles) != count:
        return b""
    if indices is None:
        indices = range(count)
    selected = list(indices)
    if any(i < 0 or i >= count for i in selected):
        return b""
    return common_profile_values(profiles[i] for i in selected)


def _quarter_turn(image, turns):
    """Rotate a quarter turn: ``turns`` is 1 (counter-clockwise) or -1.

    Callers copy the upright pixels into a contiguous array. np.rot90 returns
    a view, and copying it walks a whole image column for every output row.
    OpenCV writes the same pixels in blocks. It drops a single-channel third
    axis, so that layout and unusual dtypes keep the NumPy view.
    """
    supported_layout = image.ndim == 2 or (image.ndim == 3 and image.shape[2] in (3, 4))
    if (supported_layout and image.size and image.flags.c_contiguous
            and image.dtype in (np.uint8, np.uint16)):
        code = cv2.ROTATE_90_CLOCKWISE if turns == -1 else cv2.ROTATE_90_COUNTERCLOCKWISE
        return cv2.rotate(image, code)
    return np.rot90(image, turns)


# EXIF Orientation tag values that need a pixel transform (1 = already OK).
_EXIF_TRANSFORMS = {
    2: lambda a: a[:, ::-1],                       # mirror horizontal
    3: lambda a: np.rot90(a, 2),                   # rotate 180
    4: lambda a: a[::-1, :],                       # mirror vertical
    5: lambda a: np.rot90(a[:, ::-1], 1),          # transpose
    6: lambda a: _quarter_turn(a, -1),             # rotate 90 CW
    7: lambda a: np.rot90(a[::-1, :], 1),          # anti-transpose
    8: lambda a: _quarter_turn(a, 1),              # rotate 90 CCW
}


def _apply_orientation_value(img: np.ndarray, orientation: int) -> np.ndarray:
    transform = _EXIF_TRANSFORMS.get(int(orientation))
    if transform is not None:
        return np.ascontiguousarray(transform(img))
    return img


def apply_exif_orientation(path: str, img: np.ndarray) -> np.ndarray:
    """Rotate/flip a decoded image according to its EXIF Orientation tag.

    Cameras store sensor-native orientation and record how to display it in
    EXIF; OpenCV ignores that tag, so portrait shots load sideways without
    this correction. Returns the image unchanged when Pillow is missing or
    the tag is absent/neutral.
    """
    if not PIL_AVAILABLE:
        return img
    try:
        ext = os.path.splitext(path)[1].lower()
        if ext not in ('.jpg', '.jpeg', '.jpe', '.jfif', '.tif', '.tiff', '.png', '.webp'):
            return img
        with PILImage.open(path) as pil_img:
            orientation = read_image_exif(pil_img).get(274, 1)
        return _apply_orientation_value(img, orientation)
    except Exception as e:
        logger.debug("EXIF orientation check failed for %s: %s", path, e)
    return img


def _read_via_pil(path: str) -> Optional[np.ndarray]:
    """Decode a file OpenCV cannot (HEIC/HEIF) through Pillow.

    Returns a 3-channel BGR array like cv2.imdecode(IMREAD_COLOR), or None when
    Pillow is missing or the file is unreadable, so callers count it as a
    failed file instead of raising.
    """
    if not PIL_AVAILABLE:
        return None
    # Pillow's TIFF decoder ABORTS the process (0xC0000409) on compressed
    # 16-bit TIFFs — LZW, PackBits and colour LZW all reproduce it on Pillow
    # 11.1.0/Windows, and `cv2.imwrite` writes LZW by default. A try/except
    # cannot catch a native abort, so a stack of otherwise-readable frames
    # would take the whole app down. OpenCV decodes every one of those files
    # correctly, so TIFF simply never goes through Pillow.
    if os.path.splitext(path)[1].lower() in ('.tif', '.tiff'):
        return None
    try:
        with PILImage.open(path) as pil_img:
            validate_pil_header(path, pil_img)
            if pil_img.mode == 'CMYK':
                return cmyk_to_bgr(pil_img, path, pil_img.info.get('icc_profile', b''))
            if pil_img.mode in ('I', 'I;16', 'I;16B'):
                arr = np.array(pil_img).astype(np.uint16)
            elif 'A' in pil_img.getbands() or 'transparency' in pil_img.info:
                rgba = np.array(pil_img.convert('RGBA'))
                if np.any(rgba[:, :, 3] != 255):
                    raise UnsupportedTransparency(
                        f"Transparent input is unsupported here: {path}")
                arr = rgba[:, :, :3]
            else:
                arr = np.array(pil_img.convert('RGB'))
        if arr.ndim == 2:
            return cv2.cvtColor(np.ascontiguousarray(arr), cv2.COLOR_GRAY2BGR)
        if arr.shape[2] == 4:
            return cv2.cvtColor(arr, cv2.COLOR_RGBA2BGR)
        return cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)
    except (UnsupportedTransparency, UnsupportedDepth, UnsupportedColorSpace):
        raise
    except Exception as e:
        logger.warning("Unsupported image for PIL fallback %s: %s", path, e)
        return None


def _read_tiff_pages(path: str, scale_factor=1.0, should_cancel=None) -> Optional[List[np.ndarray]]:
    """Decode multi-page TIFF one page at a time into disk-backed frames."""
    if os.path.splitext(path)[1].lower() not in ('.tif', '.tiff') or _is_dng_tiff(path):
        return None
    import tifffile
    with tifffile.TiffFile(path) as tif:
        indices = [index for index, _ in tiff_source_pages(tif)]
    if len(indices) < 2:
        return None
    pages = []
    for index in indices:
        if should_cancel is not None and should_cancel():
            raise _DecodeCancelled()
        page = decode_tiff_page(path, index)
        pages.append(store_frame(_downscale_page(page, scale_factor)))
    return pages


def count_frames(path: str) -> int:
    """Frames a path contributes to a stack, without decoding pixels.

    TIFF reduced-image directories do not contribute source frames.
    """
    if os.path.splitext(path)[1].lower() in (".tif", ".tiff"):
        if _is_dng_tiff(path):
            return 1
        try:
            import tifffile
            with tifffile.TiffFile(path) as tif:
                return sum(1 for _ in tiff_source_pages(tif))
        except Exception:
            pass
    return 1


def _collapse_repeats(paths: list) -> list:
    """Drop consecutive duplicates from a source list.

    Every frame of a multi-page TIFF records the *same* container path, and
    each entry is expanded into all of its pages on load — so replaying such
    a list turned an N-page stack into N² frames (projects and crash
    recovery both do exactly that).
    """
    out = []
    for path in paths:
        if out and os.path.normcase(os.path.abspath(out[-1])) == os.path.normcase(
                os.path.abspath(path)):
            continue
        out.append(path)
    return out


# Parallel decoding covers plain single-frame formats whose decoder releases
# the GIL, plus single-page TIFF files (multi-page TIFFs, RAW and HEIF stay
# serial to keep peak container allocations bounded).
_PARALLEL_DECODE_FORMATS = {'.jpg', '.jpeg', '.jpe', '.jfif', '.png', '.bmp',
                            '.webp'}
_MAX_DECODE_WORKERS = 8


@dataclass
class DecodedSource:
    """One input path's contribution, in input order."""

    path: str
    pages: List[np.ndarray] = field(default_factory=list)
    error: Optional[BaseException] = None


def _decode_one_source(path: str, scale_factor: float, should_cancel=None,
                       allow_transparent_png=False, *, tiff_workers=None) -> DecodedSource:
    """Decode one source exactly as the serial loaders do (pages included)."""
    try:
        if should_cancel is not None and should_cancel():
            raise _DecodeCancelled()
        pages = _read_tiff_pages(path, scale_factor, should_cancel)
        if pages is not None:
            return DecodedSource(path, pages)
        if is_raw_source(path) or is_scaled_jpeg(path, scale_factor):
            # decode_image applies the load scale to these formats itself.
            image = decode_image(path, scale_factor=scale_factor)
            if image is None:
                return DecodedSource(path, error=ValueError("decode failed"))
            return DecodedSource(path, [image])
        if tiff_workers is not None and os.path.splitext(path)[1].lower() in ('.tif', '.tiff'):
            image = decode_tiff_page(path, maxworkers=tiff_workers)
            return DecodedSource(path, [_downscale_page(image, scale_factor)])
        image = (decode_image(path, allow_transparent_png=True)
                 if allow_transparent_png else decode_image(path))
        if image is not None and _has_transparency(image) and scale_factor != 1.0:
            raise UnsupportedTransparency("Transparent images cannot be downsampled during loading")
        if image is None:
            return DecodedSource(path, error=ValueError("decode failed"))
        return DecodedSource(path, [_downscale_page(image, scale_factor)])
    except _DecodeCancelled:
        raise
    except Exception as exc:  # noqa: BLE001 - reported per source
        return DecodedSource(path, error=exc)


class _DecodeCancelled(Exception):
    """Internal marker: a cancelled decode is not a failed file."""


def _downscale_page(image: np.ndarray, scale_factor: float, area_resizer=None) -> np.ndarray:
    """Area-resize by a reducing scale; ``area_resizer`` may decline with None."""
    if scale_factor != 1.0 and 0 < scale_factor < 1.0:
        width = max(1, int(image.shape[1] * scale_factor))
        height = max(1, int(image.shape[0] * scale_factor))
        target = (width, height)
        if area_resizer is not None:
            resized = area_resizer.resize(image, target)
            if resized is not None:
                return resized
        return cv2.resize(image, target, interpolation=cv2.INTER_AREA)
    return image


def _peek_source_size(path: str) -> Optional[Tuple[int, int, int, int]]:
    """(width, height, channels, itemsize) from the header, or None.

    Used only to size the decode budget; a header we cannot read reliably
    means "do not parallelise this source", never a guessed allocation.
    """
    ext = os.path.splitext(path)[1].lower()
    if ext in ('.tif', '.tiff'):
        try:
            import tifffile
            with tifffile.TiffFile(path) as tif:
                if tif.is_dng:
                    return None
                pages = tiff_source_pages(tif)
                _, page = next(pages)
                if next(pages, None) is not None:
                    return None
                validate_tiff_page(path, page)
                width = int(getattr(page, 'imagewidth', 0) or 0)
                height = int(getattr(page, 'imagelength', 0) or 0)
                if not _within_opencv_decode_limits(width, height):
                    return None
                channels = int(getattr(page, 'samplesperpixel', 1) or 1)
                itemsize = int(np.dtype(page.dtype).itemsize)
                if 1 <= channels <= 4:
                    return width, height, max(3, channels), itemsize
                return None
        except Exception:
            return None
    if ext not in _PARALLEL_DECODE_FORMATS or not PIL_AVAILABLE:
        return None
    try:
        with PILImage.open(path) as image:
            width, height = image.size
            bands = len(image.getbands())
            itemsize = 1 if image.mode in ("L", "RGB", "P", "CMYK") else 2
        return int(width), int(height), max(3, min(4, bands)), itemsize
    except Exception:
        return None


def iter_decoded_sources(sources, scale_factor: float = 1.0, *,
                         thread_count: int = 0,
                         resource_preference: str = "balanced",
                         should_cancel=None, allow_transparent_png=False,
                         disk_backed=False):
    """Yield DecodedSource objects in input order, with bounded parallelism.

    Sources with a known single-frame footprint decode in a window of at most
    the admitted worker count. Other sources decode alone after the window is
    drained. Results remain in input order, including failures and TIFF pages.

    The caller decides what a failed source means (GUI counts it, the CLI
    aborts); this iterator only reports it in place.
    """
    from collections import deque
    from concurrent.futures import ThreadPoolExecutor, wait

    sources = list(sources)
    if not sources:
        return

    def check_cancel():
        if should_cancel is not None and should_cancel():
            raise _DecodeCancelled()

    workers = 1
    sizes = []
    if len(sources) > 1:
        for path in sources:
            check_cancel()
            sizes.append(_peek_source_size(path))
    peeked = [size for size in sizes if size is not None]
    if len(peeked) > 1:
        try:
            requested = max(0, int(thread_count or 0))
        except (TypeError, ValueError):
            requested = 0
        from core import resource_policy as policy
        # Final resident pixels plus a decode, conversion and resize per worker.
        width = max(s[0] for s in peeked)
        height = max(s[1] for s in peeked)
        channels = max(s[2] for s in peeked)
        itemsize = max(s[3] for s in peeked)
        frame_bytes = [w * h * c * i for w, h, c, i in peeked]
        fixed = 0 if disk_backed else sum(frame_bytes)
        per_worker = max(frame_bytes) * 3
        plan = policy.plan_execution(
            policy.Workload(
                algorithm="decode", frames=len(peeked),
                height=height, width=width, channels=channels,
                itemsize=itemsize, fixed_bytes=fixed,
                per_worker_bytes=per_worker,
                outer_tasks=min(_MAX_DECODE_WORKERS, len(peeked))),
            preference=resource_preference,
            user_threads=requested)
        workers = max(1, min(_MAX_DECODE_WORKERS, plan.workers, len(peeked)))

    check_cancel()
    if workers == 1:
        for path in sources:
            check_cancel()
            yield _decode_one_source(path, scale_factor, should_cancel, allow_transparent_png)
        return

    pool = ThreadPoolExecutor(max_workers=workers)
    window = deque()
    index = 0
    try:
        while index < len(sources) or window:
            check_cancel()
            while (index < len(sources) and len(window) < workers
                   and sizes[index] is not None):
                window.append((sources[index],
                               pool.submit(_decode_one_source, sources[index],
                                           scale_factor, should_cancel, allow_transparent_png,
                                           tiff_workers=1)))
                index += 1
            if not window:
                # A serial source: decode it alone, then continue.
                path = sources[index]
                yield _decode_one_source(path, scale_factor, should_cancel, allow_transparent_png)
                index += 1
                continue
            path, future = window[0]
            for pending in window:
                if pending[1].done() and pending[1].exception() is not None:
                    pending[1].result()
            if not future.done():
                wait((future,), timeout=0.05)
                continue
            window.popleft()
            result = future.result()
            del future
            check_cancel()
            yield result
            del result
    finally:
        for _path, future in window:
            future.cancel()
        window.clear()
        pool.shutdown(wait=True, cancel_futures=True)


def drop_companion_jpegs(image_files: List[Tuple[str, str]]) -> List[Tuple[str, str]]:
    """Drop companion JPEGs that share a directory+stem with a RAW file."""
    raw_stems = set()
    for name, path in image_files:
        if is_raw_source(path):
            directory = os.path.normcase(os.path.dirname(os.path.abspath(path)))
            stem = os.path.splitext(name)[0].lower()
            raw_stems.add((directory, stem))
    if not raw_stems:
        return image_files
    kept = []
    for name, path in image_files:
        ext = os.path.splitext(name)[1].lower()
        if ext in _JPEG_EXTENSIONS:
            directory = os.path.normcase(os.path.dirname(os.path.abspath(path)))
            stem = os.path.splitext(name)[0].lower()
            if (directory, stem) in raw_stems:
                continue
        kept.append((name, path))
    return kept


def drop_companion_jpeg_paths(paths: List[str]) -> List[str]:
    """Drop companion JPEG filepaths alongside RAWs with the same stem."""
    pairs = [(os.path.basename(p), p) for p in paths]
    return [p for _, p in drop_companion_jpegs(pairs)]


class ImageStackLoader:
    """图像栈加载器"""

    SUPPORTED_FORMATS = {'.jpg', '.jpeg', '.jpe', '.jfif', '.png', '.bmp',
                         '.tiff', '.tif', '.webp'}
    if HEIF_AVAILABLE:
        SUPPORTED_FORMATS |= {'.heic', '.heif'}
    if RAWPY_AVAILABLE:
        SUPPORTED_FORMATS |= RAW_FORMATS
    from core.video_import import SUPPORTED_VIDEO_FORMATS as _VIDEO_FORMATS
    SUPPORTED_VIDEO_FORMATS = set(_VIDEO_FORMATS)

    def __init__(self):
        self.image_paths = []
        self.images = []
        self.thumbnail_size = (600, 400)
        # Native µm/px auto-detected from TIFF/DNG metadata (None = unknown);
        # source_manager divides it by the load scale for working pixels.
        self.px_size_um = None
        self.source_icc_profile = b""
        self.source_icc_profiles = ()
        self.source_exif = b""
        self.source_exifs = ()
        self.should_cancel = lambda: False
        self.progress_callback = None
        self.failed_count = 0
        self.last_load_outcome = None
        # `*_registered*` copies found beside their originals and skipped
        self.skipped_derived_count = 0

    def _drop_derived_aligned_copies(self, image_files):
        """Skip `*_registered*` files that duplicate an original in the folder.

        Older builds wrote aligned copies beside the sources. Those copies are
        not focus-stack frames: re-loading a folder after a batch turned 9
        frames into 36 and fused each frame three times. A file is skipped
        only when its original stem is present in the same folder, so a user
        who genuinely named a file `_registered` keeps it.
        """
        from utils.export_paths import derived_aligned_source

        stems = {os.path.splitext(name)[0].lower() for name, _ in image_files}
        kept = []
        for name, path in image_files:
            original = derived_aligned_source(name)
            if original and original.lower() in stems:
                continue
            kept.append((name, path))
        self.skipped_derived_count = len(image_files) - len(kept)
        return kept

    def load_linear_raw_stack(self, filepaths, scale_factor=1.0, *,
                              thread_count=0, resource_preference="balanced", expected_metadata=None):
        """Load a complete camera-linear stack, committing state only on success."""
        import inspect as py_inspect
        from collections import deque
        from concurrent.futures import ThreadPoolExecutor
        from core.resource_policy import Workload, plan_execution
        from core.source_frames import scan_source, ensure_display_preview
        from locales import trans
        from utils.logging_setup import log_operation
        # Camera calibration is inspected while building the source manifest.
        from utils.scalebar import detect_px_size_um

        self.last_load_outcome = None
        paths = list(filepaths)
        if not paths:
            self.last_load_outcome = "linear_raw_invalid"
            return False, trans.t("linear_raw_invalid"), [], []
        images = []
        px_sizes = []
        exifs = []
        metadata = expected_metadata

        def unknown_camera(profile):
            return (not profile.camera_make or not profile.camera_model
                    or (profile.camera_make, profile.camera_model) == ("OpenFocus", "Linear RAW"))

        if expected_metadata is not None and unknown_camera(expected_metadata):
            self.last_load_outcome = "linear_raw_unknown_camera"
            return False, trans.t("linear_raw_unknown_camera"), [], []
        if self.should_cancel():
            return False, 'CANCELLED', [], []
        if self.progress_callback is not None:
            self.progress_callback(0, len(paths))

        sig_params = py_inspect.signature(scan_source).parameters
        pass_manifest_outs = 'metadata_out' in sig_params and 'px_size_out' in sig_params

        def inspect_one(path):
            if self.should_cancel():
                raise InterruptedError('Source manifest cancelled')
            if not is_raw_source(path):
                return None, b"", None
            meta_holder = [] if pass_manifest_outs else None
            px_holder = [] if pass_manifest_outs else None
            kwargs = {'linear': True, 'header_only': True, 'should_cancel': self.should_cancel}
            if pass_manifest_outs:
                kwargs['metadata_out'] = meta_holder
                kwargs['px_size_out'] = px_holder
            scanned = scan_source(path, scale_factor, **kwargs)[0]
            if self.should_cancel():
                raise InterruptedError('Source manifest cancelled')
            exif_bytes = meta_holder[0][0] if meta_holder else _read_safe_exif(path)
            px_um = px_holder[0] if px_holder else detect_px_size_um(path)
            return scanned, exif_bytes, px_um

        if len(paths) == 1:
            try:
                scanned, exif_bytes, px_um = inspect_one(paths[0])
            except InterruptedError:
                return False, 'CANCELLED', [], []
            except MemoryError:
                raise
            except Exception as exc:
                if self.should_cancel():
                    return False, 'CANCELLED', [], []
                self.last_load_outcome = "linear_raw_invalid"
                return False, f"{trans.t('linear_raw_invalid')}\n{paths[0]}: {exc}", [], []
            if self.should_cancel():
                return False, 'CANCELLED', [], []
            if scanned is None:
                self.last_load_outcome = "linear_raw_invalid"
                return False, trans.t("linear_raw_invalid"), [], []
            profile = scanned.linear_metadata
            if expected_metadata is not None and unknown_camera(profile):
                self.last_load_outcome = "linear_raw_unknown_camera"
                return False, f"{trans.t('linear_raw_unknown_camera')}\n{paths[0]}", [], []
            if metadata is not None and not linear_raw_metadata_matches(metadata, profile):
                self.last_load_outcome = "linear_raw_mismatch"
                return False, f"{trans.t('linear_raw_mismatch')}\n{paths[0]}", [], []
            metadata = profile if metadata is None else metadata
            px_sizes.append(px_um)
            exifs.append(exif_bytes)
            images.append(scanned)
            if self.progress_callback is not None:
                self.progress_callback(1, 1)
        else:
            plan = plan_execution(Workload(algorithm='source_manifest', frames=len(paths),
                                           fixed_bytes=0, per_worker_bytes=64 * 1024 * 1024,
                                           outer_tasks=min(4, len(paths))),
                                  preference=resource_preference,
                                  user_threads=thread_count)
            with log_operation('linear_source_manifest', count=len(paths), workers=plan.workers), \
                    ThreadPoolExecutor(max_workers=plan.workers) as pool:
                pending = deque()
                next_index = 0
                while next_index < min(len(paths), plan.workers):
                    pending.append(pool.submit(inspect_one, paths[next_index]))
                    next_index += 1
                for index, path in enumerate(paths):
                    try:
                        image, exif_bytes, px_um = pending.popleft().result()
                    except InterruptedError:
                        return False, 'CANCELLED', [], []
                    except MemoryError:
                        raise
                    except Exception as exc:
                        if self.should_cancel():
                            return False, 'CANCELLED', [], []
                        self.last_load_outcome = "linear_raw_invalid"
                        return False, f"{trans.t('linear_raw_invalid')}\n{path}: {exc}", [], []
                    if self.should_cancel():
                        return False, 'CANCELLED', [], []
                    if image is None:
                        self.last_load_outcome = "linear_raw_invalid"
                        return False, trans.t("linear_raw_invalid"), [], []
                    profile = image.linear_metadata
                    if (expected_metadata is not None or len(paths) > 1) and unknown_camera(profile):
                        self.last_load_outcome = "linear_raw_unknown_camera"
                        return False, f"{trans.t('linear_raw_unknown_camera')}\n{path}", [], []
                    if metadata is not None and not linear_raw_metadata_matches(metadata, profile):
                        self.last_load_outcome = "linear_raw_mismatch"
                        return False, f"{trans.t('linear_raw_mismatch')}\n{path}", [], []
                    metadata = profile if metadata is None else metadata
                    px_sizes.append(px_um)
                    exifs.append(exif_bytes)
                    images.append(image)
                    if self.progress_callback is not None:
                        self.progress_callback(index + 1, len(paths))
                    if next_index < len(paths) and not self.should_cancel():
                        pending.append(pool.submit(inspect_one, paths[next_index]))
                        next_index += 1
        if self.should_cancel():
            return False, 'CANCELLED', [], []
        try:
            ensure_display_preview(images[0], should_cancel=self.should_cancel)
        except InterruptedError:
            return False, 'CANCELLED', [], []
        except (OSError, ValueError) as exc:
            self.last_load_outcome = "preview_failed"
            return False, f'Could not load source preview: {exc}', [], []
        if self.should_cancel():
            return False, 'CANCELLED', [], []
        self.images = images
        self.image_paths = paths
        self.source_exif = exifs[0] if exifs else _read_safe_exif(paths[0])
        self.source_exifs = tuple(exifs)
        self.source_icc_profile = b""
        self.source_icc_profiles = tuple(b'' for _ in images)
        self.px_size_um = _consistent_px_size_um(px_sizes)
        self.failed_count = 0
        self.linear_dng_metadata = metadata
        return True, f"Loaded {len(images)} image(s)", images, [os.path.basename(p) for p in paths]

    def folder_image_files(self, folder_path: str, exclude_paths=()) -> List[Tuple[str, str]]:
        """(name, path) of the frames `load_from_folder` reads, in listing order."""
        from utils.path_identity import PathIdentitySet

        excluded = (exclude_paths if isinstance(exclude_paths, PathIdentitySet)
                    else PathIdentitySet(exclude_paths))
        image_files = []
        with os.scandir(folder_path) as entries:
            for entry in entries:
                ext = os.path.splitext(entry.name)[1].lower()
                if ext in self.SUPPORTED_FORMATS and not entry.is_dir() and entry.path not in excluded:
                    image_files.append((entry.name, entry.path))
        return drop_companion_jpegs(self._drop_derived_aligned_copies(image_files))

    def load_from_folder(self, folder_path: str, scale_factor: float = 1.0, *,
                         thread_count: int = 0,
                         resource_preference: str = "balanced", exclude_paths=(),
                         filter_paths=None,
                         ) -> Tuple[bool, str, List[np.ndarray], List[str]]:
        self.failed_count = 0
        self.last_load_outcome = None
        self.skipped_derived_count = 0
        if not os.path.isdir(folder_path):
            self.last_load_outcome = "invalid_directory"
            return False, "Selected path is not a valid directory", [], []

        image_files = self.folder_image_files(folder_path, exclude_paths)

        if not image_files:
            self.last_load_outcome = "no_supported_files"
            return False, "No supported image files found in the folder", [], []

        image_files.sort(key=lambda x: natural_sort_key(x[0]))

        paths = [path for _, path in image_files]
        if filter_paths is not None:
            paths = filter_paths(paths)
            if not paths:
                return False, "No file paths provided", [], []
        result = self.load_from_filepaths(paths, scale_factor, thread_count=thread_count,
                                          resource_preference=resource_preference)
        if result[0] and self.skipped_derived_count:
            return (True, result[1] + f" (skipped {self.skipped_derived_count} aligned copies)",
                    result[2], result[3])
        return result

    def load_from_video(self, video_path: str, scale_factor: float = 1.0) -> Tuple[bool, str, List[np.ndarray], List[str]]:
        from core.video_import import video_failure_outcome
        self.last_load_outcome = None
        loaded_images = []

        def append_frame(frame):
            loaded_images.append(store_frame(frame))

        ok, message = self._decode_video(video_path, scale_factor, append_frame)
        if not ok:
            if message != 'CANCELLED':
                self.last_load_outcome = video_failure_outcome(message)
            return False, message, [], []
        filenames = self._set_video_frames(video_path, loaded_images)
        return True, message, loaded_images, filenames

    def _decode_video(self, video_path, scale_factor, append_frame):
        if not os.path.isfile(video_path):
            return False, "Video file does not exist"

        ext = os.path.splitext(video_path)[1].lower()
        if ext not in self.SUPPORTED_VIDEO_FORMATS:
            return False, f"Unsupported video format: {ext}"

        cap = cv2.VideoCapture(video_path)
        frame_index = 0

        try:
            if not cap.isOpened():
                return False, "Failed to open video file"
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            if self.progress_callback is not None:
                self.progress_callback(0, total_frames)

            while True:
                if self.should_cancel():
                    return False, 'CANCELLED'
                ret, frame = cap.read()
                if not ret:
                    break

                append_frame(_downscale_page(frame, scale_factor))
                frame_index += 1
                if self.progress_callback is not None:
                    self.progress_callback(frame_index, total_frames)
        finally:
            cap.release()

        if self.should_cancel():
            return False, 'CANCELLED'

        if not frame_index:
            return False, "No frames could be extracted from the video"

        message = f"Loaded {frame_index} frame(s) from video"
        if total_frames > 0 and frame_index < total_frames:
            message += f" (expected: {total_frames})"
        return True, message

    def _set_video_frames(self, video_path, loaded_images):
        frame_count = len(loaded_images)
        video_name = os.path.splitext(os.path.basename(video_path))[0]
        filenames = [f"{video_name}_frame_{index:04d}.png" for index in range(frame_count)]
        source_paths = [os.path.abspath(video_path)] * frame_count
        empty_metadata = (b"",) * frame_count

        self.images = loaded_images
        self.image_paths = source_paths
        self.source_exif = b""
        self.source_exifs = empty_metadata
        self.source_icc_profile = b""
        self.source_icc_profiles = empty_metadata
        self.px_size_um = None
        self.linear_dng_metadata = None
        self.failed_count = 0

        return filenames

    def is_video_file(self, filepath: str) -> bool:
        ext = os.path.splitext(filepath)[1].lower()
        return ext in self.SUPPORTED_VIDEO_FORMATS

    def load_from_filepaths(self, filepaths: list[str], scale_factor: float = 1.0, *,
                            thread_count: int = 0,
                            resource_preference: str = "balanced"):
        """Open headers and prepare the first display in an admitted background job."""
        from collections import deque
        from concurrent.futures import ThreadPoolExecutor, wait
        from itertools import islice
        from threading import Event
        from core.resource_policy import cpu_capacity, probe_resources, ram_budget
        from core.source_frames import _PREVIEW_WORKING_BYTES, scan_source, ensure_display_preview
        from utils.logging_setup import log_operation
        from utils.scalebar import detect_px_size_um

        self.last_load_outcome = None
        sources = _collapse_repeats(list(filepaths))
        if not sources:
            self.last_load_outcome = "no_file_paths"
            return False, "No file paths provided", [], []
        images, names, paths, px_sizes, exifs, profiles = [], [], [], [], [], []
        failed = 0
        exif = b""
        snapshot = probe_resources()
        workers = max(1, min(len(sources), 8, int(thread_count or 8),
                             cpu_capacity(snapshot, resource_preference),
                             ram_budget(snapshot) // _PREVIEW_WORKING_BYTES))
        stop_scans = Event()

        def scan_cancelled():
            return stop_scans.is_set() or self.should_cancel()

        def inspect(path):
            if scan_cancelled():
                raise _DecodeCancelled()
            metadata = []
            px_size_holder = []
            try:
                frames = scan_source(path, scale_factor, header_only=True,
                                     should_cancel=scan_cancelled,
                                     metadata_out=metadata,
                                     px_size_out=px_size_holder)
                if len(metadata) != len(frames):
                    metadata = _frame_metadata(path, frames, scan_cancelled)
                px_um = px_size_holder[0] if px_size_holder else detect_px_size_um(path)
                return (frames, metadata, px_um), None
            except (SourceExifTooLarge, _DecodeCancelled, MemoryError):
                raise
            except Exception as exc:
                return ([], [], None), exc
        if self.progress_callback is not None:
            self.progress_callback(0, len(sources))
        with log_operation('source_manifest', count=len(sources), preview_threads=workers):
            # Alpha validation can decode a strip even in a header-only
            # scan. Keep its work and the completed descriptors bounded.
            with ThreadPoolExecutor(max_workers=workers) as pool:
                pending_paths = iter(sources)
                window = deque()
                first_preview_future = None
                try:
                    for path in islice(pending_paths, workers):
                        if self.should_cancel():
                            raise _DecodeCancelled()
                        window.append(pool.submit(inspect, path))
                    for done, path in enumerate(sources, 1):
                        future = window.popleft()
                        while not future.done():
                            if self.should_cancel():
                                raise _DecodeCancelled()
                            wait((future,), timeout=.05)
                        if self.should_cancel():
                            raise _DecodeCancelled()
                        (frames, metadata, px_um), error = future.result()
                        if error is not None:
                            if isinstance(error, InterruptedError):
                                return False, 'CANCELLED', [], []
                            if isinstance(error, UnsupportedTransparency):
                                from locales import trans
                                self.last_load_outcome = "unsupported_transparency"
                                return False, trans.t('transparent_desktop_unsupported').format(path=path), [], []
                            failed += 1
                            from utils.logging_setup import get_logger
                            get_logger(__name__).warning('Source preview failed path=%s: %s', path, error)
                        elif frames:
                            for frame_exif, frame_icc in metadata:
                                if not exif:
                                    exif = frame_exif
                                exifs.append(frame_exif)
                                profiles.append(frame_icc)
                            px_sizes.append(px_um)
                            stem = os.path.splitext(os.path.basename(path))[0]
                            images.extend(frames)
                            paths.extend([path] * len(frames))
                            names.extend(f'{stem}_page_{index + 1:03d}.tif' if len(frames) > 1
                                         else os.path.basename(path) for index, frame in enumerate(frames))
                            # RAW display can fall back to unpacking the full sensor.
                            if (first_preview_future is None and workers >= 2 and done < len(sources)
                                    and not getattr(images[0], 'raw_sensor_shape', ())):
                                first_preview_future = pool.submit(
                                    ensure_display_preview, images[0], should_cancel=scan_cancelled,
                                )
                        if self.progress_callback is not None:
                            self.progress_callback(done, len(sources))
                        if self.should_cancel():
                            raise _DecodeCancelled()
                        next_path = next(pending_paths, None)
                        if next_path is not None:
                            window.append(pool.submit(inspect, next_path))
                    if first_preview_future is not None:
                        while not first_preview_future.done():
                            if self.should_cancel():
                                raise _DecodeCancelled()
                            wait((first_preview_future,), timeout=.05)
                except _DecodeCancelled:
                    return False, 'CANCELLED', [], []
                finally:
                    stop_scans.set()
                    for future in window:
                        future.cancel()
                    if first_preview_future is not None:
                        first_preview_future.cancel()
        if not images:
            self.last_load_outcome = "no_images_loaded"
            return False, 'Could not load any image files', [], []
        if self.should_cancel():
            return False, 'CANCELLED', [], []
        try:
            if first_preview_future is not None:
                first_preview_future.result()
            else:
                ensure_display_preview(images[0], should_cancel=self.should_cancel)
        except InterruptedError:
            return False, 'CANCELLED', [], []
        except UnsupportedTransparency:
            from locales import trans
            self.last_load_outcome = "unsupported_transparency"
            return False, trans.t('transparent_desktop_unsupported').format(path=images[0].path), [], []
        except (OSError, ValueError) as exc:
            self.last_load_outcome = "preview_failed"
            return False, f'Could not load source preview: {exc}', [], []
        if self.should_cancel():
            return False, 'CANCELLED', [], []
        self.images, self.image_paths = images, paths
        self.source_exif = exif
        self.source_exifs = tuple(exifs)
        self.px_size_um = _consistent_px_size_um(px_sizes)
        self.source_icc_profiles = tuple(profiles)
        self.source_icc_profile = common_profile_values(profiles)
        self.failed_count = failed
        self.last_load_outcome = "partial_decode" if failed else None
        message = f'Loaded {len(images)} image(s)'
        if failed:
            message += f' (failed: {failed})'
        return True, message, images, names

    def create_pixmaps(self, images: List[np.ndarray], max_size: Tuple[int, int] = (800, 600)) -> list:
        pixmaps = []
        for img in images:
            pixmap = self._cv_to_pixmap(img, max_size)
            pixmaps.append(pixmap)
        return pixmaps

    def create_thumbnails(self, images: List[np.ndarray], thumb_size: int = 40) -> list:
        thumbnails = []
        for img in images:
            from core.source_frames import display_image, preview_ready
            if not preview_ready(img):
                from PyQt6.QtGui import QPixmap
                thumbnails.append(QPixmap())
                continue
            img = display_image(img)
            if img.ndim == 3 and img.shape[2] == 4:
                from utils.image_utils import composite_transparent_for_display
                img = composite_transparent_for_display(img)
            h, w = img.shape[:2]
            if h <= 0 or w <= 0:
                raise ValueError(f"Invalid image dimensions: {w}x{h}")
            scale = thumb_size / max(h, w)
            new_w = max(1, int(w * scale))
            new_h = max(1, int(h * scale))

            resized = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_AREA)
            pixmap = self._cv_to_pixmap(to_display_uint8(resized), (thumb_size, thumb_size))
            thumbnails.append(pixmap)
        return thumbnails

    def _cv_to_pixmap(self, cv_img: np.ndarray, max_size: Optional[Tuple[int, int]] = None):
        # Imported lazily: the headless PyPI package uses this module for
        # decoding without PyQt6 installed.
        from utils.image_utils import cv2_to_pixmap
        from core.source_frames import display_image
        cv_img = display_image(cv_img)

        if max_size is not None:
            if cv_img.ndim == 3 and cv_img.shape[2] == 4:
                from utils.image_utils import composite_transparent_for_display
                cv_img = composite_transparent_for_display(cv_img)
            h, w = cv_img.shape[:2]
            max_w, max_h = max_size

            scale = min(max_w / w, max_h / h)
            if scale < 1.0:
                new_w = max(1, int(w * scale))
                new_h = max(1, int(h * scale))
                cv_img = cv2.resize(cv_img, (new_w, new_h), interpolation=cv2.INTER_AREA)

        return cv2_to_pixmap(cv_img)

    def get_image_info(self, index: int) -> dict:
        if not self.images or index < 0 or index >= len(self.images):
            return {}

        img = self.images[index]
        path = self.image_paths[index] if index < len(self.image_paths) else ""

        return {
            'index': index,
            'path': path,
            'filename': os.path.basename(path) if path else "",
            'shape': img.shape,
            'size': f"{img.shape[1]}x{img.shape[0]}",
            'channels': img.shape[2] if len(img.shape) > 2 else 1,
            'dtype': img.dtype
        }

    @staticmethod
    def missing_timestamps(images_with_times: list) -> int:
        """How many frames in the group have no capture time."""
        return sum(1 for item in images_with_times if item[2] is None)

    def get_image_timestamp(self, filepath: str) -> Optional[float]:
        if not PIL_AVAILABLE:
            return None
        if is_raw_source(filepath):
            from utils.raw_exif import read_raw_timestamp
            ts = read_raw_timestamp(filepath)
            if ts is not None:
                return ts

        try:
            with PILImage.open(filepath) as img:
                exif_data = read_image_exif(img)
                date_time_original = exif_data.get_ifd(0x8769).get(36867) or exif_data.get(36867)
                if isinstance(date_time_original, str) and date_time_original:
                    return datetime.strptime(date_time_original, '%Y:%m:%d %H:%M:%S').timestamp()
        except (OSError, ValueError, TypeError, AttributeError, KeyError, EOFError):
            pass

        if not is_raw_source(filepath):
            return None
        return None

    def load_images_with_timestamps(self, folder_path: str, sort_by: str = 'filename',
                                    scale_factor: float = 1.0, *,
                                    thread_count: int = 0,
                                    resource_preference: str = "balanced", exclude_paths=()):
        """Decode through the normal loader, preserving all container pages.

        Each entry retains its real source path, export name and page EXIF.
        """
        ok, message, images, filenames = self.load_from_folder(
            folder_path, scale_factor, thread_count=thread_count,
            resource_preference=resource_preference, exclude_paths=exclude_paths)
        if not ok:
            return ok, message, [], []
        timestamps = {path: self.get_image_timestamp(path) for path in dict.fromkeys(self.image_paths)}
        data = [(path, image, timestamps[path], filename, exif)
                for path, image, filename, exif in zip(self.image_paths, images, filenames,
                                                       self.source_exifs)]
        if sort_by == 'timestamp':
            data.sort(key=lambda item: (item[2] is None, item[2] or 0, natural_sort_key(item[3])))
        else:
            data.sort(key=lambda item: natural_sort_key(item[3]))
        return True, message, data, [item[3] for item in data]

    def split_by_count(
        self,
        images_with_times: List[Tuple[str, np.ndarray, Optional[float]]],
        count_per_stack: int
    ) -> List[List[Tuple[str, np.ndarray, Optional[float]]]]:
        # The dialog's stepper returns a float even with decimals=0; range()
        # rejects it with TypeError. Normalise at this boundary rather than
        # weakening the generic numeric widget.
        try:
            count_per_stack = int(round(float(count_per_stack)))
        except (TypeError, ValueError):
            count_per_stack = 1
        if count_per_stack <= 0:
            count_per_stack = 1

        stacks = []
        for i in range(0, len(images_with_times), count_per_stack):
            stack = images_with_times[i:i + count_per_stack]
            if stack:
                stacks.append(stack)

        return stacks

    def split_by_time_threshold(
        self,
        images_with_times: list,
        threshold_seconds: float
    ) -> list:
        """Group by capture gaps; the last group keeps trailing frames.

        Frames without a timestamp cannot be placed in time, so they start a
        new group instead of being silently merged into whichever neighbour
        happened to come first. `missing_timestamps()` lets the UI say how
        many there are.
        """
        try:
            threshold_seconds = float(threshold_seconds)
        except (TypeError, ValueError):
            threshold_seconds = 1.0
        if threshold_seconds <= 0:
            threshold_seconds = 1.0

        stacks = []
        current_stack = []

        for i, item in enumerate(images_with_times):
            timestamp = item[2]
            if i == 0:
                current_stack.append(item)
                continue

            if timestamp is None:
                if current_stack:
                    stacks.append(current_stack)
                current_stack = [item]
                continue

            prev_timestamp = images_with_times[i - 1][2]
            if prev_timestamp is None:
                stacks.append(current_stack)
                current_stack = [item]
                continue

            time_diff = timestamp - prev_timestamp
            if time_diff > threshold_seconds:
                if current_stack:
                    stacks.append(current_stack)
                current_stack = [item]
            else:
                current_stack.append(item)

        if current_stack:
            stacks.append(current_stack)

        return stacks

    def split_adaptive(
        self,
        images_with_times: list,
        *,
        descriptors=None,
        thread_count: int = 0,
        progress_callback=None,
    ) -> list:
        """Group consecutive frames into focus stacks using adaptive visual similarity."""
        from core.adaptive_split import split_entries_adaptive

        stacks, _descriptors, _similarities = split_entries_adaptive(
            images_with_times,
            descriptors=descriptors,
            thread_count=thread_count,
            should_cancel=self.should_cancel,
            progress_callback=progress_callback,
        )
        return stacks

    def get_stack_info(
        self,
        stacks: List[List[Tuple[str, np.ndarray, Optional[float]]]]
    ) -> List[Dict[str, Any]]:
        info_list = []
        for i, stack in enumerate(stacks):
            count = len(stack)
            first_img = stack[0][1]
            height, width = first_img.shape[:2]

            timestamps = [item[2] for item in stack if item[2] is not None]
            if timestamps:
                first_time = datetime.fromtimestamp(min(timestamps)).strftime('%H:%M:%S')
                last_time = datetime.fromtimestamp(max(timestamps)).strftime('%H:%M:%S')
                time_range = f"{first_time}-{last_time}"
            else:
                time_range = "Unknown"

            info_list.append({
                'stack_index': i,
                'name': f"Stack {i + 1}",
                'count': count,
                'resolution': f"{width}x{height}",
                'time_range': time_range
            })

        return info_list
