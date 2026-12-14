"""Image stack loader and format-dispatching image/metadata decoders."""

from collections import deque
from concurrent.futures import ThreadPoolExecutor, wait
from contextlib import nullcontext
from dataclasses import dataclass, field
from datetime import datetime
import math
import mmap
import os
from threading import Event
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

try:
    from PIL import Image as PILImage, ImageOps  # noqa: F401
    PIL_AVAILABLE = True
except ImportError:
    PIL_AVAILABLE = False

HEIF_AVAILABLE = __import__("importlib.util", fromlist=["find_spec"]).find_spec("pillow_heif") is not None
def _heif_gate(path):  # side effect: register pillow-heif's PIL opener once, before the first .heic/.heif read
    if not globals().get("_HEIF_OPENER_READY") and os.path.splitext(os.fspath(path))[1].lower() in ('.heic', '.heif'):
        from pillow_heif import register_heif_opener
        register_heif_opener(); globals()["_HEIF_OPENER_READY"] = True

try:
    import rawpy
    RAWPY_AVAILABLE = True
except ImportError:
    RAWPY_AVAILABLE = False

from core.frame_storage import store_frame
from utils.image_utils import SourceExifTooLarge, _sanitize_exif, export_exif, read_image_exif, to_display_uint8
from utils.logging_setup import get_logger
from utils.sorting import natural_sort_key

logger = get_logger(__name__)

RAW_FORMATS = {
    '.3fr', '.arw', '.bay', '.cap', '.cr2', '.cr3', '.crw', '.dc2', '.dcr', '.dng', '.erf', '.fff', '.gpr', '.iiq', '.k25', '.kc2',
    '.kdc', '.mdc', '.mef', '.mos', '.mrw', '.nef', '.nrw', '.orf', '.ori', '.pef', '.raf', '.raw', '.rdc', '.rw2', '.rwl', '.srf', '.sr2', '.srw', '.sti', '.x3f',
}
_JPEG_EXTENSIONS = ('.jpg', '.jpeg', '.jpe', '.jfif')
_TIFF_EXTENSIONS = ('.tif', '.tiff')
_EXIF_IMAGE_EXTENSIONS = ('.jpg', '.jpeg', '.jpe', '.jfif', '.png', '.webp')
_PARALLEL_DECODE_FORMATS = {'.jpg', '.jpeg', '.jpe', '.jfif', '.png', '.bmp', '.webp'}
_MAX_DECODE_WORKERS = 8
# Small pages still amortize a bounded strip pool: 1024x768 LZW decodes ~2x faster in parallel.
_PARALLEL_STRIP_MIN_PIXELS = 1 << 18
_TIFF_SWAP_BAND_BYTES = 4 << 20
_OPENCV_DECODE_MAX_DIMENSION = 1 << 20
_OPENCV_DECODE_MAX_PIXELS = 1 << 30
_OPENCV_DECODE_LIMIT_OVERRIDES = ('OPENCV_IO_MAX_IMAGE_WIDTH', 'OPENCV_IO_MAX_IMAGE_HEIGHT', 'OPENCV_IO_MAX_IMAGE_PIXELS')
TIFF_STRIP_DECODE_MARGIN_BYTES = 8 * 1024 ** 2
_RAW_TIFF_MAGICS = {b"II*\x00", b"MM\x00*", b"IIRO", b"IIRS", b"MMOR", b"IIU\x00", b"II+\x00", b"MM\x00+"}
_EXIF_SNAPSHOT_LIMIT = 16 * 1024 * 1024


class UnsupportedTransparency(ValueError):
    """The source cannot be processed without losing transparency."""


class UnsupportedDepth(ValueError):
    """A display source has samples outside the supported uint8/uint16 domain."""


class UnsupportedColorSpace(ValueError):
    """A source cannot be converted to RGB without guessing its color layout."""


class _ExifReadLimit(Exception):
    def __init__(self, size):
        self.size = size


class _BoundedExifReader:
    def __init__(self, stream):
        self.stream, self.remaining = stream, _EXIF_SNAPSHOT_LIMIT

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


class _DecodeCancelled(Exception):
    """Internal marker: a cancelled decode is not a failed file."""


@dataclass
class DecodedSource:
    path: str
    pages: List[np.ndarray] = field(default_factory=list)
    error: Optional[BaseException] = None


def is_scaled_jpeg(path, scale_factor):
    return 0 < scale_factor < 1 and os.path.splitext(path)[1].lower() in _JPEG_EXTENSIONS


def _is_dng_tiff(path):
    if os.path.splitext(path)[1].lower() not in _TIFF_EXTENSIONS:
        return False
    try:
        import tifffile
        with tifffile.TiffFile(path) as tif:
            return bool(tif.is_dng)
    except (OSError, ValueError, tifffile.TiffFileError):
        return False


def is_raw_source(path):
    return _heif_gate(path) or os.path.splitext(os.fspath(path))[1].lower() in RAW_FORMATS or _is_dng_tiff(path)


def tiff_source_pages(tif):
    return ((i, page) for i, page in enumerate(tif.pages) if not getattr(page, 'is_reduced', False))


def _get_tiff_page(tif, page=None):
    return next(tiff_source_pages(tif))[1] if page is None else tif.pages[page]


def _raw_oriented_size(sizes):
    w, h, aspect = sizes.width, sizes.height, float(sizes.pixel_aspect)
    if aspect < 1:
        h = round(h / aspect)
    elif aspect > 1:
        w = round(w * aspect)
    return (h, w) if sizes.flip in (4, 5, 6, 7) else (w, h)


def source_dimensions(path, page=None):
    """Read a still image or TIFF page's dimensions before allocating pixels."""
    ext = os.path.splitext(os.fspath(path))[1].lower()
    if is_raw_source(path):
        if not RAWPY_AVAILABLE:
            raise ValueError('Camera RAW support is unavailable (rawpy/LibRaw).')
        from core.raw_develop import load_raw_develop_settings, open_raw_with_dng_fallback
        with open_raw_with_dng_fallback(path, load_raw_develop_settings(), rawpy_module=rawpy) as (raw, _):
            return raw.sizes.width, raw.sizes.height
    if ext in _TIFF_EXTENSIONS:
        import tifffile
        with tifffile.TiffFile(path) as tif:
            entry = _get_tiff_page(tif, page)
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
            sh, sw = raw_sensor_shape(raw.sizes)
            out_bytes = max(1, int(raw.sizes.width)) * max(1, int(raw.sizes.height)) * 6
        require_memory(raw_decode_bytes(sw, sh, out_bytes, file_size), user_limit=user_limit)
        return
    encoded_bytes = file_size * 2
    require_memory(encoded_bytes, user_limit=user_limit)
    w, h = source_dimensions(path)
    require_memory(w * h * 32 + encoded_bytes, user_limit=user_limit)


def linear_raw_metadata_matches(first, second):
    return (first.camera_make == second.camera_make and first.camera_model == second.camera_model
            and first.profile_tags == second.profile_tags
            and np.allclose(first.color_matrix, second.color_matrix, rtol=1e-5, atol=1e-7)
            and np.allclose(first.as_shot_neutral, second.as_shot_neutral, rtol=1e-5, atol=1e-7))


def _consistent_px_size_um(values):
    if not values or (first := values[0]) is None or not math.isfinite(first) or first <= 0:
        return None
    for value in values[1:]:
        if value is None or not math.isfinite(value) or not math.isclose(float(value), float(first), rel_tol=1e-6, abs_tol=1e-9):
            return None
    return float(first)


def _validate_depth(path, dtype):
    if (dtype := np.dtype(dtype)).kind != 'u' or dtype.itemsize not in (1, 2):
        raise UnsupportedDepth(f"Unsupported input depth: {path} (dtype={dtype}). "
                               "Convert this image to unsigned 8-bit or 16-bit RGB; samples are not scaled automatically.")


def _is_icc_header(profile, color_space):
    return (isinstance(profile, bytes) and len(profile) >= 128 and profile[16:20] == color_space
            and profile[36:40] == b'acsp' and int.from_bytes(profile[:4], 'big') == len(profile))


def _cmyk_profiles(path, profile):
    from io import BytesIO
    from PIL import ImageCms
    from utils.image_utils import srgb_icc_profile
    try:
        destination = ImageCms.ImageCmsProfile(BytesIO(srgb_icc_profile()))
        if not profile:
            return None, destination
        if not _is_icc_header(profile, b'CMYK'):
            raise ValueError('expected an embedded CMYK ICC profile')
        return ImageCms.buildTransformFromOpenProfiles(ImageCms.ImageCmsProfile(BytesIO(profile)), destination, 'CMYK', 'RGB'), destination
    except (OSError, ValueError, TypeError, ImageCms.PyCMSError) as exc:
        raise UnsupportedColorSpace(f"Invalid or incompatible CMYK ICC profile: {path}: {exc}") from exc


def cmyk_to_bgr(image, path, profile=b''):
    from PIL import ImageCms
    if image.mode != 'CMYK':
        raise UnsupportedColorSpace(f"Expected CMYK samples: {path} (mode={image.mode})")
    transform, _ = _cmyk_profiles(path, profile)
    rgb = ImageCms.applyTransform(image, transform) if transform is not None else image.convert('RGB')
    return cv2.cvtColor(np.asarray(rgb), cv2.COLOR_RGB2BGR)


def _pil_source_dtype(image):
    if image.format == 'PNG':
        stream = image.fp
        pos = stream.tell()
        try:
            stream.seek(24)
            return np.dtype(np.uint16 if stream.read(1) == b'\x10' else np.uint8)
        finally:
            stream.seek(pos)
    return np.dtype(np.uint16 if image.mode in ('I', 'I;16', 'I;16B', 'I;16L') else np.uint8)


def validate_pil_header(path, image, *, stream=None):
    if image.mode == 'F':
        _validate_depth(path, np.float32)
    if image.mode == 'I':
        if stream is None:
            with open(path, 'rb') as source:
                header = source.read(26)
        else:
            pos = stream.tell()
            try:
                stream.seek(0)
                header = stream.read(26)
            finally:
                stream.seek(pos)
        if not (header[:8] == b'\x89PNG\r\n\x1a\n' and len(header) == 26 and header[24] == 16):
            _validate_depth(path, np.int32)
    if image.mode == 'CMYK':
        _cmyk_profiles(path, image.info.get('icc_profile', b''))


def tiff_palette_bgr(page, indices):
    colors = page.colormap[::-1].T
    if indices.dtype == np.uint8:
        colors = (colors if colors.max() < 256 else colors >> 8).astype(np.uint8)
    return np.ascontiguousarray(colors)[indices]


def decode_indexed_tiff_page(page):
    return _orient_tiff_pixels(page, tiff_palette_bgr(page, page.asarray(out='memmap' if page.is_memmappable else None, maxworkers=1)))


def _orient_tiff_pixels(page, image):
    tag = page.tags.get('Orientation')
    transform = _EXIF_TRANSFORMS.get(int(tag.value)) if tag is not None else None
    return np.ascontiguousarray(transform(image)) if transform is not None else image


def _within_opencv_decode_limits(width, height):
    return (min(width, height) > 0 and max(width, height) <= _OPENCV_DECODE_MAX_DIMENSION
            and width * height <= _OPENCV_DECODE_MAX_PIXELS
            and not any(name in os.environ for name in _OPENCV_DECODE_LIMIT_OVERRIDES))


def _normalize_bgr(image, *, src_rgb=False, preserve_grayscale=False):
    if image.ndim == 2:
        return image if preserve_grayscale else cv2.cvtColor(np.ascontiguousarray(image), cv2.COLOR_GRAY2BGR)
    if image.ndim == 3:
        ch = image.shape[2]
        if ch == 1:
            gray = image[:, :, 0]
            return gray if preserve_grayscale else cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
        if ch == 3:
            return rgb_to_bgr(image) if src_rgb else image
        if ch == 4:
            return cv2.cvtColor(image, cv2.COLOR_RGBA2BGR if src_rgb else cv2.COLOR_BGRA2BGR)
    return image


def _stored_tiff_layout(page):
    photometric, rgb = int(page.photometric), int(page.photometric) == 2
    orientation = page.tags.get('Orientation')
    if (int(page.compression) != 1 or int(page.predictor) != 1 or page.is_tiled or int(page.planarconfig) != 1
            or int(page.fillorder) != 1 or page.extrasamples or photometric not in (1, 2)
            or page.samplesperpixel != (3 if rgb else 1) or page.dtype.kind != 'u' or page.dtype.itemsize not in (1, 2)
            or page.bitspersample != page.dtype.itemsize * 8 or (orientation is not None and int(orientation.value) != 1)):
        return None
    rows, width, per_strip = int(page.imagelength), int(page.imagewidth), int(page.rowsperstrip)
    row_bytes, shape = width * page.samplesperpixel * page.dtype.itemsize, ((rows, width, 3) if rgb else (rows, width))
    if per_strip < 1 or tuple(page.shape) != shape or not _within_opencv_decode_limits(width, rows) or (rgb and row_bytes > _TIFF_SWAP_BAND_BYTES):
        return None
    offsets, counts, strip_count = page.dataoffsets, page.databytecounts, (rows + per_strip - 1) // per_strip
    if len(offsets) != strip_count or len(counts) != strip_count or offsets[0] <= 0:
        return None
    first_offset = offset = int(offsets[0])
    for index, (start, size) in enumerate(zip(offsets, counts)):
        if start != offset or size != row_bytes * min(per_strip, rows - index * per_strip):
            return None
        offset += size
    return first_offset, shape, page.dtype.newbyteorder(page.parent.byteorder), rgb


def _exchange_red_blue(image):
    if image.size == 0:
        return
    if (image.dtype == np.uint16 and image.ndim == 3 and image.shape[2] == 3
            and image.flags.c_contiguous and image.flags.aligned and image.flags.writeable):
        from core._native import load_native
        if (swap := getattr(load_native(), 'of_align_swap_bgr_inplace_rows', None)) is not None:
            swap(image, 0, image.shape[0])
            return
    rows = max(1, _TIFF_SWAP_BAND_BYTES // (image.shape[1] * 3 * image.dtype.itemsize))
    band = np.empty((min(rows, image.shape[0]),) + image.shape[1:], image.dtype)
    for start in range(0, image.shape[0], rows):
        stop = min(image.shape[0], start + rows)
        cv2.cvtColor(image[start:stop], cv2.COLOR_RGB2BGR, dst=band[:stop - start])
        np.copyto(image[start:stop], band[:stop - start])


def _read_stored_tiff_page(stream, layout):
    offset, shape, dtype, rgb = layout
    if offset + math.prod(shape) * dtype.itemsize > stream.size:
        return None
    image = np.empty(shape, dtype.newbyteorder('='))
    view, done = memoryview(image).cast('B'), 0
    stream.seek(offset)
    while done < view.nbytes:
        if not (got := stream.readinto(view[done:])):
            return None
        done += got
    if not dtype.isnative:
        image = image.view(dtype).byteswap(inplace=True).view(dtype.newbyteorder('='))
    if rgb:
        _exchange_red_blue(image)
    return image


def _tiff_tag_val(page, name, default):
    tag = page.tags.get(name)
    return tag.value if tag is not None else default


def validate_tiff_page(path, page):
    """Validate display TIFF metadata only; return whether samples are CMYK."""
    _validate_depth(path, page.dtype)
    photometric = int(page.photometric)
    if photometric == 3:
        cmap = page.tags.get('ColorMap')
        if page.samplesperpixel != 1 or not 1 <= page.bitspersample <= 16 or cmap is None or cmap.count != 3 * (1 << page.bitspersample) or int(cmap.dtype) != 3:
            raise UnsupportedColorSpace(f"Invalid indexed TIFF color map or sample layout: {path}")
        return False
    if photometric != 5:
        return False
    import tifffile
    if (np.dtype(page.dtype).itemsize != 1 or page.bitspersample != 8 or page.samplesperpixel != 4
            or int(page.planarconfig) != 1 or page.extrasamples or _tiff_tag_val(page, 'InkSet', 1) != 1
            or _tiff_tag_val(page, 'NumberOfInks', 4) != 4 or int(page.predictor) not in (1, 2)):
        raise UnsupportedColorSpace(
            f"Unsupported CMYK TIFF layout: {path} (dtype={page.dtype}, bits={page.bitspersample}, "
            f"samples={page.samplesperpixel}, planar={page.planarconfig}). Convert to 8-bit or 16-bit RGB TIFF.")
    compression = int(page.compression)
    try:
        if compression not in (1, 5, 8, 32946, 32773):
            raise ValueError('only supported lossless CMYK codecs are accepted')
        tifffile.TIFF.DECOMPRESSORS[compression]
    except (KeyError, ImportError, ValueError) as exc:
        raise UnsupportedColorSpace(f"Unsupported CMYK TIFF compression: {path} ({page.compression}). "
                                    "Convert to uncompressed RGB TIFF or install the required TIFF codec.") from exc
    _cmyk_profiles(path, _tiff_tag_val(page, 'InterColorProfile', b''))
    return True


def _decode_strips_parallel(page, maxworkers):
    try:
        return _decode_strip_runs(page, maxworkers)
    except Exception:
        return None


def _contiguous_strip_runs(handle, offsets, counts, limit):
    if hasattr(offsets, 'tolist'):
        offsets, counts = offsets.tolist(), counts.tolist()
    size, runs, first, start, end = handle.size, [], 0, 0, 0
    for index, (offset, count) in enumerate(zip(offsets, counts)):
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
    import tifffile
    predictor, dtype = int(page.predictor), page.dtype
    if predictor not in (1, 2) or dtype not in (np.uint8, np.uint16):
        return None
    try:
        decompress = tifffile.TIFF.DECOMPRESSORS[int(page.compression)]
        unpredict = None if predictor == 1 else tifffile.TIFF.UNPREDICTORS[predictor]
    except (KeyError, ImportError, NotImplementedError):
        return None
    rows, width, samples = int(page.imagelength), int(page.imagewidth), int(page.samplesperpixel)
    per_strip, strips = int(page.rowsperstrip), len(page.dataoffsets)
    if (workers := max(1, min(int(maxworkers or 1), strips, os.cpu_count() or 1))) < 2:
        return None
    handle, counts, image = page.parent.filehandle, page.databytecounts, np.empty((rows, width, samples), dtype)
    stored, itemsize = dtype.newbyteorder(page.parent.byteorder), dtype.itemsize
    direct = stored == dtype

    def decode(block, first, last, segments):
        flat = block.reshape(-1)
        target, position = (flat.view(np.uint8) if direct else None), 0
        for index in range(first, last):
            count, seg = min(per_strip, rows - index * per_strip) * width * samples, segments[index - first]
            if direct:
                if decompress(seg, out=target[position * itemsize:(position + count) * itemsize]).size < count * itemsize:
                    raise ValueError(f'strip {index} is shorter than its rows')
                position += count
            else:
                decoded = np.frombuffer(decompress(seg, out=count * itemsize), stored)
                if decoded.size < count:
                    raise ValueError(f'strip {index} is shorter than its rows')
                flat[:count] = decoded[:count]
                flat = flat[count:]
        if unpredict is not None:
            unpredict(block, axis=-2, out=block)
    runs = _contiguous_strip_runs(handle, page.dataoffsets, counts, max(1 << 18, -(-int(sum(counts)) // (workers * 4))))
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
                view, segments, pos = memoryview(data), [], 0
                for index in range(first, last):
                    start, pos = pos, pos + int(counts[index])
                    segments.append(view[start:pos])
                decode(image[first * per_strip:min(rows, last * per_strip)], first, last, segments)
            list(pool.map(decode_run, runs))
        else:
            stored_segments = [None] * strips
            for data, index in handle.read_segments(page.dataoffsets, counts, lock=handle.lock, flat=True):
                stored_segments[index] = data
            step = -(-strips // workers)
            list(pool.map(lambda s: decode(image[s * per_strip:min(rows, (s + step) * per_strip)],
                                           s, min(s + step, strips), stored_segments[s:s + step]), range(0, strips, step)))
    return image.reshape(rows, width) if samples == 1 else image


def _parallel_strip_page(page, size):
    photometric, rows, width = int(page.photometric), page.imagelength, page.imagewidth
    offsets, counts = page.dataoffsets, page.databytecounts
    if (page.is_tiled or int(page.compression) not in (5, 8, 32946, 32773)
            or int(page.planarconfig) != 1 or int(page.fillorder) != 1 or photometric not in (1, 2)
            or page.samplesperpixel != (3 if photometric == 2 else 1) or page.extrasamples
            or page.dtype not in (np.uint8, np.uint16) or page.bitspersample != page.dtype.itemsize * 8
            or rows * width < _PARALLEL_STRIP_MIN_PIXELS or not _within_opencv_decode_limits(width, rows) or page.rowsperstrip < 1):
        return False
    strips = (rows + page.rowsperstrip - 1) // page.rowsperstrip
    return not (strips < 4 or len(offsets) != strips or len(counts) != strips
                or any(o <= 0 or c <= 0 or o + c > size for o, c in zip(offsets, counts)))


def strip_tiff_page_bytes(page, size):
    orientation = page.tags.get('Orientation')
    if (orientation is not None and int(orientation.value) != 1) or not _parallel_strip_page(page, size):
        return 0
    return int(sum(page.databytecounts))


def _decode_compressed_tiff_page(tif, page, maxworkers):
    channels, (rows, width) = (3 if int(page.photometric) == 2 else 1), (page.imagelength, page.imagewidth)
    if not _parallel_strip_page(page, tif.filehandle.size):
        return None
    if maxworkers is None:
        from utils.platform_utils import physical_core_count
        maxworkers = min(_MAX_DECODE_WORKERS, physical_core_count())
    try:
        if (image := _decode_strips_parallel(page, maxworkers)) is None:
            image = page.asarray(maxworkers=maxworkers)
    except (KeyError, ImportError, OSError, RuntimeError, ValueError):
        return None
    shape = (rows, width, 3) if channels == 3 else (rows, width)
    if image.shape != shape or image.dtype != page.dtype or not image.dtype.isnative:
        return None
    if channels == 3:
        _exchange_red_blue(image)
    return _orient_tiff_pixels(page, image)


def _opencv_tiff_page(path, page_index, page, maxworkers):
    """Decode one page with OpenCV's libtiff reader when it is the faster equal path.

    OpenCV releases the GIL inside libtiff, so it scales across frames while the
    Python strip runner barely does. Only layouts verified pixel-equal to the
    existing decoders are admitted, and only when a parallel strip decode was
    requested; every other page keeps the existing path.
    """
    if page_index < 0 or maxworkers is None or int(maxworkers) <= 1:
        return None
    dtype, channels = page.dtype, int(page.samplesperpixel)
    orientation = page.tags.get('Orientation')
    if (dtype not in (np.uint8, np.uint16) or not dtype.isnative
            or int(page.bitspersample) != dtype.itemsize * 8
            or int(page.planarconfig) != 1 or int(page.fillorder) != 1
            or int(page.photometric) not in (0, 1, 2) or channels not in (1, 3, 4)
            or not _within_opencv_decode_limits(page.imagewidth, page.imagelength)
            or _stored_tiff_layout(page) is not None
            or (orientation is not None and int(orientation.value) != 1)):
        return None
    decode = getattr(cv2, 'imdecodemulti', None)
    if decode is None:
        return None
    try:
        with open(path, 'rb') as stream:
            mapped = np.memmap(stream, dtype=np.uint8, mode='r')
            try:
                ok, pages = decode(mapped, flags=cv2.IMREAD_UNCHANGED,
                                   range=(page_index, page_index + 1))
            finally:
                del mapped
    except (OSError, ValueError, cv2.error):
        return None
    if not ok or len(pages) != 1:
        return None
    image = pages[0]
    expected_shape = ((page.imagelength, page.imagewidth) if channels == 1
                      else (page.imagelength, page.imagewidth, channels))
    if image.shape != expected_shape or image.dtype != dtype:
        return None
    return image


def decode_tiff_page(path, page_index=None, *, preserve_grayscale=False, maxworkers=None, tif=None):
    """Decode a validated display TIFF page, applying its orientation exactly once.

    ``tif`` reuses an already-open ``TiffFile`` handle; the caller keeps ownership.
    """
    import tifffile
    context = tifffile.TiffFile(path) if tif is None else nullcontext(tif)
    with context as tif:
        page_index, page = next(tiff_source_pages(tif)) if page_index is None else (page_index, tif.pages[page_index])
        cmyk = validate_tiff_page(path, page)
        if int(page.photometric) == 3:
            return decode_indexed_tiff_page(page)
        if cmyk:
            samples = page.asarray(maxworkers=maxworkers)
            _validate_depth(path, samples.dtype)
            if samples.dtype != np.uint8 or samples.shape != (page.imagelength, page.imagewidth, 4):
                raise UnsupportedColorSpace(f"Unexpected CMYK TIFF decoded layout: {path}: {samples.shape}/{samples.dtype}")
            return _orient_tiff_pixels(page, cmyk_to_bgr(PILImage.fromarray(samples, 'CMYK'), path, _tiff_tag_val(page, 'InterColorProfile', b'')))
        if page.samplesperpixel == 2:
            try:
                samples = page.asarray(maxworkers=maxworkers)
            except (ImportError, ValueError) as exc:
                raise UnsupportedTransparency('TIFF alpha cannot be validated without a TIFF codec') from exc
            gray, alpha = (samples[0], samples[1]) if page.planarconfig == 2 else (samples[..., 0], samples[..., 1])
            if np.min(alpha) != np.iinfo(samples.dtype).max:
                raise UnsupportedTransparency(f"Transparent TIFF pages are unsupported: {path}")
            del samples, alpha
            gray = np.ascontiguousarray(gray)
            _validate_depth(path, gray.dtype)
            if int(page.photometric) == 0:
                gray = np.iinfo(gray.dtype).max - gray
            return _orient_tiff_pixels(page, _normalize_bgr(gray, preserve_grayscale=preserve_grayscale))
        if (opencv := _opencv_tiff_page(path, page_index, page, maxworkers)) is not None:
            _validate_depth(path, opencv.dtype)
            if _has_transparency(opencv):
                raise UnsupportedTransparency(f"Transparent TIFF pages are unsupported: {path}")
            return _normalize_bgr(opencv, preserve_grayscale=preserve_grayscale)
        stored = _stored_tiff_layout(page) if page_index >= 0 else None
        image = _read_stored_tiff_page(tif.filehandle, stored) if stored is not None else None
        if image is None and page_index >= 0:
            image = _decode_compressed_tiff_page(tif, page, maxworkers)
    if image is None:
        ok, decoded = cv2.imdecodemulti(np.memmap(path, dtype=np.uint8, mode='r'), flags=cv2.IMREAD_UNCHANGED, range=(page_index, page_index + 1))
        if not ok or len(decoded) != 1:
            raise ValueError(f"Could not decode TIFF page {page_index + 1}: {path}")
        image = decoded[0]
    _validate_depth(path, image.dtype)
    if _has_transparency(image):
        raise UnsupportedTransparency(f"Transparent TIFF pages are unsupported: {path}")
    return _normalize_bgr(image, preserve_grayscale=preserve_grayscale)


def _png_gray_key(data) -> Optional[int]:
    header = bytes(data[:33])
    if len(header) < 33 or header[:8] != b'\x89PNG\r\n\x1a\n' or header[12:16] != b'IHDR':
        return None
    bits, colour_type = header[24], header[25]
    if colour_type != 0 or bits not in (1, 2, 4, 8, 16):
        return None
    offset = 8
    while offset + 8 <= len(data):
        length, kind = int.from_bytes(bytes(data[offset:offset + 4]), 'big'), bytes(data[offset + 4:offset + 8])
        if kind == b'tRNS':
            if length != 2 or offset + 10 > len(data):
                return None
            key, top = int.from_bytes(bytes(data[offset + 8:offset + 10]), 'big'), (1 << bits) - 1
            return None if key > top else (key if bits >= 8 else key * (255 // top))
        if kind in (b'IDAT', b'IEND'):
            return None
        offset += 12 + length
    return None


def _apply_png_gray_key(data, gray: np.ndarray) -> np.ndarray:
    key = _png_gray_key(data)
    if key is None or not (hidden := (gray == key)).any():
        return gray
    image = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGRA)
    image[:, :, 3][hidden] = 0
    return image


def _has_transparency(image: np.ndarray) -> bool:
    from core.source_frames import SourceFrame
    if isinstance(image, SourceFrame):
        return image.ndim == 3 and image.shape[2] == 4
    if image.ndim != 3 or image.shape[2] != 4:
        return False
    return image.dtype not in (np.uint8, np.uint16) or (image.size > 0 and np.min(image[:, :, 3]) != np.iinfo(image.dtype).max)


def rgb_to_bgr(rgb: np.ndarray) -> np.ndarray:
    if rgb.ndim == 3 and rgb.shape[2] == 3 and rgb.dtype in (np.uint8, np.uint16):
        return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    return np.ascontiguousarray(rgb[:, :, ::-1])


def _raw_half_size(raw, scale_factor: float) -> bool:
    return (0 < scale_factor <= 0.5 and raw.raw_type == rawpy.RawType.Flat and raw.num_colors == 3
            and np.shape(raw.raw_pattern) == (2, 2) and raw.sizes.width % 2 == 0 and raw.sizes.height % 2 == 0)


def _read_raw(path: str, scale_factor: float = 1.0, *, settings=None, should_cancel=None, select_pixels=None) -> Optional[np.ndarray]:
    if not RAWPY_AVAILABLE:
        return None
    from core.raw_develop import RawDevelopSettings, _check_develop_cancel, build_rawpy_postprocess_kwargs, load_raw_develop_settings, open_raw_with_dng_fallback
    from core.resource_policy import ResourceLimitError, raw_decode_bytes, raw_sensor_shape, require_memory
    from utils.performance_profile import current as current_profile
    profile, cfg = current_profile(), (settings.normalized() if isinstance(settings, RawDevelopSettings) else load_raw_develop_settings())
    try:
        with open_raw_with_dng_fallback(path, cfg, rawpy_module=rawpy, should_cancel=should_cancel) as (raw, opened_path):
            (sh, sw), (w, h) = raw_sensor_shape(raw.sizes), _raw_oriented_size(raw.sizes)
            out_scale = scale_factor if 0 < scale_factor < 1 else 1
            require_memory(raw_decode_bytes(sw, sh, max(1, int(w * out_scale)) * max(1, int(h * out_scale)) * 6, os.path.getsize(opened_path)))
            _check_develop_cancel(should_cancel)
            with profile.stage('raw.unpack'):
                raw.unpack()
            _check_develop_cancel(should_cancel)
            half_size = _raw_half_size(raw, scale_factor)
            cam_wb = getattr(raw, "camera_whitebalance", None) if cfg.wb_mode == "custom" else None
            post_kwargs = build_rawpy_postprocess_kwargs(cfg, bps=16, half_size=half_size, camera_wb=cam_wb, rawpy_module=rawpy)
            with profile.stage('raw.postprocess'):
                rgb = raw.postprocess(**post_kwargs)
        _check_develop_cancel(should_cancel)
        if not half_size:
            rgb = _downscale_page(rgb, scale_factor)
        elif (target := (max(1, int(w * scale_factor)), max(1, int(h * scale_factor)))) != (rgb.shape[1], rgb.shape[0]):
            rgb = cv2.resize(rgb, target, interpolation=cv2.INTER_AREA)
        if select_pixels is not None:
            rgb = select_pixels(rgb)
        if rgb.ndim == 3 and rgb.shape[2] == 3 and rgb.dtype in (np.uint8, np.uint16) and rgb.flags.c_contiguous and rgb.flags.writeable:
            _exchange_red_blue(rgb)
            return rgb
        return _normalize_bgr(rgb, src_rgb=True)
    except (InterruptedError, ResourceLimitError):
        raise
    except Exception as exc:
        from utils.linear_dng import develop_linear, is_dng_file, load_linear_raw
        if is_dng_file(path):
            try:
                linear_bgr, meta = load_linear_raw(path, scale_factor=scale_factor, develop_settings=cfg, should_cancel=should_cancel)
                if select_pixels is not None:
                    linear_bgr = select_pixels(linear_bgr)
                return develop_linear(linear_bgr, meta, develop_settings=cfg, should_cancel=should_cancel)
            except (InterruptedError, ResourceLimitError):
                raise
            except Exception as dng_exc:
                if isinstance(exc, (rawpy.LibRawFileUnsupportedError, rawpy.LibRawDataError)):
                    logger.warning('Unsupported compressed or unreadable DNG %s: %s', path, exc)
                    raise ValueError(f"Unsupported compressed or unreadable DNG ({path}): {exc}") from exc
                logger.warning('Failed to read DNG %s: %s', path, dng_exc)
        return None


def _decode_jpeg_bgr_into(path, encoded_bytes, destination):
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
            and decoded.dtype == destination.dtype and decoded.ctypes.data == destination.ctypes.data)


def _decode_png_fast(path: str, raw_bytes: bytes, *, allow_transparent_png: bool, preserve_grayscale: bool) -> Optional[np.ndarray]:
    if len(raw_bytes) < 33 or raw_bytes[:8] != b'\x89PNG\r\n\x1a\n' or raw_bytes[12:16] != b'IHDR' or raw_bytes[24] not in (8, 16) or raw_bytes[25] not in (0, 2, 4, 6):
        return None
    try:
        import imagecodecs
        decoder = getattr(imagecodecs, 'spng_decode' if raw_bytes[24] == 8 else 'png_decode', None)
        decoded = None if decoder is None else decoder(raw_bytes)
    except Exception:
        return None
    if decoded is None or decoded.dtype.type not in (np.uint8, np.uint16):
        return None
    if not decoded.dtype.isnative:
        decoded = np.ascontiguousarray(decoded, dtype=decoded.dtype.newbyteorder('='))
    if _has_transparency(decoded):
        if allow_transparent_png:
            return cv2.cvtColor(decoded, cv2.COLOR_RGBA2BGRA)
        raise UnsupportedTransparency(f"Transparent input is unsupported here: {path}. "
                                      "Matching rectangular PNG transparency is supported in the desktop and CLI workflows; see the manual.")
    if decoded.ndim not in (2, 3) or (decoded.ndim == 3 and decoded.shape[2] not in (3, 4)):
        return None
    return _normalize_bgr(decoded, src_rgb=True, preserve_grayscale=preserve_grayscale)


def _decode_jpeg_fast(raw_bytes: bytes, jpeg_mode: str, preserve_grayscale: bool) -> Optional[np.ndarray]:
    try:
        import imagecodecs
        if jpeg_mode == 'L':
            img = imagecodecs.jpeg8_decode(raw_bytes, outcolorspace='GRAY')
            return _normalize_bgr(img, preserve_grayscale=preserve_grayscale) if img is not None and img.ndim == 2 else None
        bgr = getattr(getattr(imagecodecs.JPEG8, 'CS', None), 'EXT_BGR', None) if jpeg_mode == 'RGB' else None
        img = imagecodecs.jpeg8_decode(raw_bytes, outcolorspace=bgr if bgr is not None else 'RGB')
        if img is not None and img.ndim == 3 and img.shape[2] == 3:
            return _normalize_bgr(img, src_rgb=(bgr is None))
        if img is not None and img.ndim == 2 and not preserve_grayscale:
            return _normalize_bgr(img)
    except (ImportError, OSError, RuntimeError, ValueError, TypeError, AttributeError):
        return None
    return None


def _jpeg_reduced_flag(denominator, grayscale):
    gray = {2: cv2.IMREAD_REDUCED_GRAYSCALE_2, 4: cv2.IMREAD_REDUCED_GRAYSCALE_4, 8: cv2.IMREAD_REDUCED_GRAYSCALE_8}
    color = {2: cv2.IMREAD_REDUCED_COLOR_2, 4: cv2.IMREAD_REDUCED_COLOR_4, 8: cv2.IMREAD_REDUCED_COLOR_8}
    return (gray if grayscale else color)[denominator]


def decode_jpeg_reduced(path, denominator: int, *, grayscale: bool = False) -> Optional[np.ndarray]:
    """Decode a JPEG at ``1 / denominator`` DCT scale without allocating the full raster.

    ``np.fromfile`` keeps Unicode paths safe; EXIF orientation is left to the
    caller exactly like every other reduced decode here.
    """
    if denominator not in (2, 4, 8):
        raise ValueError(f'DCT reduction must be 2, 4 or 8: {denominator}')
    return cv2.imdecode(np.fromfile(path, dtype=np.uint8),
                        _jpeg_reduced_flag(denominator, grayscale) | cv2.IMREAD_IGNORE_ORIENTATION)


def _decode_jpeg_dct_scaled(raw_bytes, jpeg_mode, jpeg_size, jpeg_scale, preserve_grayscale, area_resizer):
    """Decode a large scaled JPEG at DCT resolution, then resize to the exact target.

    Loads at 50% and below would otherwise decode the full raster only to
    downscale it; the reduced IDCT cuts decode time and peak RAM several fold.
    The bit-exact precision contract keeps the legacy full-decode path instead.
    Returns ``None`` whenever that path must be used or the reduced decode fails.
    """
    if not (0 < jpeg_scale <= 0.5) or jpeg_mode not in ('L', 'RGB') or max(jpeg_size) < 1024:
        return None
    from core.precision import BIT_EXACT, precision_mode
    if precision_mode() == BIT_EXACT:
        return None
    # The gate guarantees 1/2 >= jpeg_scale, so the largest fitting factor exists.
    den = next(d for d in (8, 4, 2) if 1.0 / d >= jpeg_scale)
    reduced = cv2.imdecode(np.frombuffer(raw_bytes, dtype=np.uint8),
                           _jpeg_reduced_flag(den, jpeg_mode == 'L' and preserve_grayscale) | cv2.IMREAD_IGNORE_ORIENTATION)
    if reduced is None:
        return None
    target = (max(1, round(jpeg_size[0] * jpeg_scale)), max(1, round(jpeg_size[1] * jpeg_scale)))
    if (reduced.shape[1], reduced.shape[0]) != target:
        resized = area_resizer.resize(reduced, target) if area_resizer is not None else None
        reduced = resized if resized is not None else cv2.resize(reduced, target, interpolation=cv2.INTER_AREA)
    return _normalize_bgr(reduced, preserve_grayscale=preserve_grayscale)


def decode_image(path: str, *, allow_transparent_png: bool = False, preserve_grayscale: bool = False,
                 scale_factor: float = 1.0, area_resizer=None, raw_develop_settings=None) -> Optional[np.ndarray]:
    """Decode an oriented still image, rejecting unsupported transparency."""
    ext = os.path.splitext(path)[1].lower()
    if is_raw_source(path):
        return _read_raw(path, scale_factor) if raw_develop_settings is None else _read_raw(path, scale_factor, settings=raw_develop_settings)
    if ext in _TIFF_EXTENSIONS:
        return decode_tiff_page(path, preserve_grayscale=preserve_grayscale)
    jpeg_scale = scale_factor if is_scaled_jpeg(path, scale_factor) else 1.0
    jpeg_mode = jpeg_size = raw_bytes = None
    png_fast, orientation = False, 1
    single_open = PIL_AVAILABLE and (ext in _JPEG_EXTENSIONS or ext == '.png')

    def _inspect_header(header, *, stream=None):
        nonlocal jpeg_mode, jpeg_size, png_fast, orientation
        validate_pil_header(path, header, stream=stream)
        if ext in _JPEG_EXTENSIONS and header.format == 'JPEG':
            jpeg_mode, jpeg_size = header.mode, header.size
        if single_open or ext == '.webp':
            try:
                orientation = int(read_image_exif(header).get(274, 1))
            except SourceExifTooLarge:
                raise
            except Exception:
                pass
        if header.mode == 'CMYK':
            return _apply_orientation_value(_downscale_page(cmyk_to_bgr(header, path, header.info.get('icc_profile', b'')), jpeg_scale, area_resizer), orientation)
        if single_open:
            png_fast = ext == '.png' and header.format == 'PNG' and 'transparency' not in header.info and _within_opencv_decode_limits(*header.size)
        return None
    if single_open:
        with open(path, 'rb') as fh:
            with PILImage.open(fh) as header:
                if (cmyk_img := _inspect_header(header, stream=fh)) is not None:
                    return cmyk_img
            fh.seek(0)
            raw_bytes = fh.read()
    elif PIL_AVAILABLE:
        with PILImage.open(path) as header:
            if (cmyk_img := _inspect_header(header)) is not None:
                return cmyk_img
    if raw_bytes is not None:
        if (dct_scaled := _decode_jpeg_dct_scaled(raw_bytes, jpeg_mode, jpeg_size, jpeg_scale,
                                                  preserve_grayscale, area_resizer)) is not None:
            return _apply_orientation_value(dct_scaled, orientation)
        img = (_decode_png_fast(path, raw_bytes, allow_transparent_png=allow_transparent_png, preserve_grayscale=preserve_grayscale)
               if png_fast else _decode_jpeg_fast(raw_bytes, jpeg_mode, preserve_grayscale) if jpeg_mode is not None else None)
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
        if _has_transparency(unchanged):
            if allow_transparent_png and ext == '.png':
                return _apply_orientation_value(unchanged, orientation)
            raise UnsupportedTransparency(f"Transparent input is unsupported here: {path}. "
                                          "Matching rectangular PNG transparency is supported in the desktop and CLI workflows; see the manual.")
    img = (_normalize_bgr(unchanged, preserve_grayscale=preserve_grayscale)
           if unchanged is not None and unchanged.dtype in (np.uint8, np.uint16)
           and ext in ('.png', '.jpg', '.jpeg', '.jpe', '.jfif', '.bmp', '.webp', '.tif', '.tiff') else None)
    if img is None:
        img = cv2.imdecode(data, cv2.IMREAD_ANYDEPTH | cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
    if img is None:
        if jpeg_mode in ('L', 'RGB'):
            del unchanged, data, raw_bytes
            from core.resource_policy import require_memory
            require_memory(16 * jpeg_size[0] * jpeg_size[1] + 128 * jpeg_size[0] + 128 * 1024)
        img = _read_via_pil(path)
    if img is not None:
        _validate_depth(path, img.dtype)
        img = _apply_orientation_value(_downscale_page(img, jpeg_scale, area_resizer), orientation)
    return img


def _read_raw_exif_bytes(path: str) -> bytes:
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
    src = PILImage.Exif()
    src.endian, src.bigtiff = tif.byteorder, tif.is_bigtiff
    try:
        src.load_from_fp(_BoundedExifReader(tif.filehandle), page.offset)
        clean = _sanitize_exif(src)
    except _ExifReadLimit as exc:
        raise SourceExifTooLarge(path, exc.size, _EXIF_SNAPSHOT_LIMIT) from exc
    return clean.tobytes() if clean is not None else b''


def _read_exif_bytes(path: str, page: Optional[int] = None) -> bytes:
    if not PIL_AVAILABLE:
        return b''
    try:
        ext = os.path.splitext(path)[1].lower()
        if is_raw_source(path):
            return _read_raw_exif_bytes(path)
        if ext in _TIFF_EXTENSIONS:
            import tifffile
            with tifffile.TiffFile(path) as tif:
                return _tiff_page_exif(tif, _get_tiff_page(tif, page), path)
        if ext not in _EXIF_IMAGE_EXTENSIONS:
            return b''
        with PILImage.open(path) as image:
            return _exif_bytes_from_image(image)
    except SourceExifTooLarge:
        raise
    except Exception:
        return b''


def _read_safe_exif(path: str, page: Optional[int] = None) -> bytes:
    return _safe_exif_bytes(path, _read_exif_bytes(path) if page is None else _read_exif_bytes(path, page))


def _safe_exif_bytes(path, raw):
    if not (raw := raw or b''):
        return b""
    try:
        cleaned = export_exif(raw)
        data = cleaned.tobytes() if cleaned is not None else b""
    except Exception:
        data = raw
    if len(data) > _EXIF_SNAPSHOT_LIMIT:
        raise SourceExifTooLarge(path, len(data), _EXIF_SNAPSHOT_LIMIT)
    return data


def _display_profile(path, profile, cmyk):
    if not cmyk and not _is_icc_header(profile, b'RGB '):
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
    embedded, cmyk = _tiff_tag_val(page, 'InterColorProfile', b''), int(page.photometric) == 5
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
    from functools import lru_cache
    if output_color is None:
        from core.raw_develop import load_raw_develop_settings
        output_color = load_raw_develop_settings().output_color

    @lru_cache(maxsize=8)
    def _build(color_key: str) -> bytes:
        if color_key == "srgb":
            from utils.image_utils import srgb_icc_profile
            return srgb_icc_profile()
        try:
            import imagecodecs
            if color_key == "adobe":
                return bytes(imagecodecs.cms_profile("adobergb"))
            specs = {
                "prophoto": ((0.7347, 0.2653, 0.1596, 0.8404, 0.0366, 0.0001), 1.8),
                "wide": ((0.735, 0.265, 0.115, 0.826, 0.157, 0.018), 2.2),
            }
            if color_key in specs:
                primaries, gamma = specs[color_key]
                return bytes(imagecodecs.cms_profile("rgb", whitepoint=(0.3457, 0.3585), primaries=primaries, gamma=gamma))
        except Exception:
            return b""
        return b""
    return _build(str(output_color or "srgb").strip().lower())


def _read_icc_profile(path: str, page: Optional[int] = None) -> bytes:
    if not PIL_AVAILABLE:
        return b''
    if is_raw_source(path):
        return _raw_output_icc_profile()
    try:
        if os.path.splitext(path)[1].lower() in _TIFF_EXTENSIONS:
            import tifffile
            with tifffile.TiffFile(path) as tif:
                return (_tiff_page_profile(path, tif.pages[page]) if page is not None
                        else common_profile_values(_tiff_page_profile(path, entry) for _, entry in tiff_source_pages(tif)))
        with PILImage.open(path) as image:
            return _pil_image_profile(path, image)
    except UnsupportedColorSpace:
        raise
    except (OSError, ValueError, TypeError, EOFError):
        return b''


def _frame_metadata(path, frames, should_cancel):
    if not PIL_AVAILABLE or is_raw_source(path) or os.path.splitext(path)[1].lower() not in _TIFF_EXTENSIONS:
        exif, profile = _read_safe_exif(path), _read_icc_profile(path)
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
                    raw, profile = _tiff_page_exif(tif, page, path), _tiff_page_profile(path, page)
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
    if not PIL_AVAILABLE:
        return b'', b''
    raw_exif = (_exif_bytes_from_image(image, pre_exif=pre_exif)
                if os.path.splitext(path)[1].lower() in _EXIF_IMAGE_EXTENSIONS else b'')
    try:
        profile = _pil_image_profile(path, image)
    except UnsupportedColorSpace:
        raise
    except (OSError, ValueError, TypeError, EOFError):
        profile = b''
    return _safe_exif_bytes(path, raw_exif), profile


def common_profile_values(profiles) -> bytes:
    common = None
    for profile in profiles:
        if not profile or (common is not None and profile != common):
            return b""
        common = profile
    return common or b""


def common_icc_profile(paths) -> bytes:
    return common_profile_values(_read_icc_profile(path) for path in dict.fromkeys(paths))


def stack_icc_profile(window, indices=None) -> bytes:
    profiles = getattr(window, "image_icc_profiles", ()) or ()
    count = len(getattr(window, "raw_images", ()) or ())
    if len(profiles) != count:
        return b""
    selected = list(range(count) if indices is None else indices)
    return b"" if any(i < 0 or i >= count for i in selected) else common_profile_values(profiles[i] for i in selected)


def _quarter_turn(image, turns):
    if (image.ndim == 2 or (image.ndim == 3 and image.shape[2] in (3, 4))) and image.size and image.flags.c_contiguous and image.dtype in (np.uint8, np.uint16):
        return cv2.rotate(image, cv2.ROTATE_90_CLOCKWISE if turns == -1 else cv2.ROTATE_90_COUNTERCLOCKWISE)
    return np.rot90(image, turns)


_EXIF_TRANSFORMS = {
    2: lambda a: a[:, ::-1], 3: lambda a: np.rot90(a, 2), 4: lambda a: a[::-1, :],
    5: lambda a: np.rot90(a[:, ::-1], 1), 6: lambda a: _quarter_turn(a, -1),
    7: lambda a: np.rot90(a[::-1, :], 1), 8: lambda a: _quarter_turn(a, 1),
}


def _apply_orientation_value(img: np.ndarray, orientation: int) -> np.ndarray:
    transform = _EXIF_TRANSFORMS.get(int(orientation))
    return np.ascontiguousarray(transform(img)) if transform is not None else img


def apply_exif_orientation(path: str, img: np.ndarray) -> np.ndarray:
    if not PIL_AVAILABLE:
        return img
    try:
        if os.path.splitext(path)[1].lower() not in ('.jpg', '.jpeg', '.jpe', '.jfif', '.tif', '.tiff', '.png', '.webp'):
            return img
        with PILImage.open(path) as pil_img:
            orientation = read_image_exif(pil_img).get(274, 1)
        return _apply_orientation_value(img, orientation)
    except Exception as e:
        logger.debug("EXIF orientation check failed for %s: %s", path, e)
    return img


def _read_via_pil(path: str) -> Optional[np.ndarray]:
    if not PIL_AVAILABLE or os.path.splitext(path)[1].lower() in _TIFF_EXTENSIONS:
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
                    raise UnsupportedTransparency(f"Transparent input is unsupported here: {path}")
                arr = rgba[:, :, :3]
            else:
                arr = np.array(pil_img.convert('RGB'))
        return _normalize_bgr(arr, src_rgb=True)
    except (UnsupportedTransparency, UnsupportedDepth, UnsupportedColorSpace):
        raise
    except Exception as e:
        logger.warning("Unsupported image for PIL fallback %s: %s", path, e)
        return None


def _read_tiff_pages(path: str, scale_factor=1.0, should_cancel=None) -> Optional[List[np.ndarray]]:
    if os.path.splitext(path)[1].lower() not in _TIFF_EXTENSIONS or _is_dng_tiff(path):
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
        pages.append(store_frame(_downscale_page(decode_tiff_page(path, index), scale_factor)))
    return pages


def count_frames(path: str) -> int:
    if os.path.splitext(path)[1].lower() in _TIFF_EXTENSIONS and not _is_dng_tiff(path):
        try:
            import tifffile
            with tifffile.TiffFile(path) as tif:
                return sum(1 for _ in tiff_source_pages(tif))
        except Exception:
            pass
    return 1


def _collapse_repeats(paths: list) -> list:
    out = []
    for path in paths:
        if out and os.path.normcase(os.path.abspath(out[-1])) == os.path.normcase(os.path.abspath(path)):
            continue
        out.append(path)
    return out


def _decode_one_source(path: str, scale_factor: float, should_cancel=None,
                       allow_transparent_png=False, *, tiff_workers=None) -> DecodedSource:
    try:
        if should_cancel is not None and should_cancel():
            raise _DecodeCancelled()
        pages = _read_tiff_pages(path, scale_factor, should_cancel)
        if pages is not None:
            return DecodedSource(path, pages)
        if is_raw_source(path) or is_scaled_jpeg(path, scale_factor):
            image = decode_image(path, scale_factor=scale_factor)
            return DecodedSource(path, [image]) if image is not None else DecodedSource(path, error=ValueError("decode failed"))
        if tiff_workers is not None and os.path.splitext(path)[1].lower() in _TIFF_EXTENSIONS:
            return DecodedSource(path, [_downscale_page(decode_tiff_page(path, maxworkers=tiff_workers), scale_factor)])
        image = decode_image(path, allow_transparent_png=True) if allow_transparent_png else decode_image(path)
        if image is not None and _has_transparency(image) and scale_factor != 1.0:
            raise UnsupportedTransparency("Transparent images cannot be downsampled during loading")
        return DecodedSource(path, [_downscale_page(image, scale_factor)]) if image is not None else DecodedSource(path, error=ValueError("decode failed"))
    except _DecodeCancelled:
        raise
    except Exception as exc:
        return DecodedSource(path, error=exc)


def _downscale_page(image: np.ndarray, scale_factor: float, area_resizer=None) -> np.ndarray:
    if scale_factor != 1.0 and 0 < scale_factor < 1.0:
        target = (max(1, int(image.shape[1] * scale_factor)), max(1, int(image.shape[0] * scale_factor)))
        if area_resizer is not None and (resized := area_resizer.resize(image, target)) is not None:
            return resized
        return cv2.resize(image, target, interpolation=cv2.INTER_AREA)
    return image


def _peek_source_size(path: str) -> Optional[Tuple[int, int, int, int]]:
    ext = os.path.splitext(path)[1].lower()
    if ext in _TIFF_EXTENSIONS:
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
                w, h = int(getattr(page, 'imagewidth', 0) or 0), int(getattr(page, 'imagelength', 0) or 0)
                if not _within_opencv_decode_limits(w, h):
                    return None
                ch = int(getattr(page, 'samplesperpixel', 1) or 1)
                return (w, h, max(3, ch), int(np.dtype(page.dtype).itemsize)) if 1 <= ch <= 4 else None
        except Exception:
            return None
    if ext not in _PARALLEL_DECODE_FORMATS or not PIL_AVAILABLE:
        return None
    try:
        with PILImage.open(path) as image:
            w, h = image.size
            return int(w), int(h), max(3, min(4, len(image.getbands()))), (1 if image.mode in ("L", "RGB", "P", "CMYK") else 2)
    except Exception:
        return None


def _wait_future(fut, should_cancel):
    while not fut.done():
        if should_cancel():
            raise _DecodeCancelled()
        wait((fut,), timeout=0.05)


def _iter_ordered_futures(pool, items, submit_fn, workers, should_cancel):
    from itertools import islice
    iterator, window = iter(items), deque()
    try:
        for item in islice(iterator, workers):
            if should_cancel():
                raise _DecodeCancelled()
            window.append((item, pool.submit(submit_fn, item)))
        while window:
            item, future = window[0]
            _wait_future(future, should_cancel)
            if should_cancel():
                raise _DecodeCancelled()
            window.popleft()
            yield item, future
            if (nxt := next(iterator, None)) is not None and not should_cancel():
                window.append((nxt, pool.submit(submit_fn, nxt)))
    finally:
        for _, future in window:
            future.cancel()


def iter_decoded_sources(sources, scale_factor: float = 1.0, *, thread_count: int = 0, resource_preference: str = "balanced",
                         should_cancel=None, allow_transparent_png=False, disk_backed=False):
    if not (sources := list(sources)):
        return

    def _check():
        if should_cancel is not None and should_cancel():
            raise _DecodeCancelled()
    workers, sizes = 1, []
    if len(sources) > 1:
        for path in sources:
            _check()
            sizes.append(_peek_source_size(path))
    peeked = [s for s in sizes if s is not None]
    if len(peeked) > 1:
        try:
            requested = max(0, int(thread_count or 0))
        except (TypeError, ValueError):
            requested = 0
        from core import resource_policy as policy
        frame_bytes = [w * h * c * i for w, h, c, i in peeked]
        plan = policy.plan_execution(
            policy.Workload(algorithm="decode", frames=len(peeked), height=max(s[1] for s in peeked),
                            width=max(s[0] for s in peeked), channels=max(s[2] for s in peeked),
                            itemsize=max(s[3] for s in peeked), fixed_bytes=0 if disk_backed else sum(frame_bytes),
                            per_worker_bytes=max(frame_bytes) * 3, outer_tasks=min(_MAX_DECODE_WORKERS, len(peeked))),
            preference=resource_preference, user_threads=requested)
        workers = max(1, min(_MAX_DECODE_WORKERS, plan.workers, len(peeked)))
    _check()
    if workers == 1:
        for path in sources:
            _check()
            yield _decode_one_source(path, scale_factor, should_cancel, allow_transparent_png)
        return
    with ThreadPoolExecutor(max_workers=workers) as pool:
        window, index = deque(), 0
        try:
            while index < len(sources) or window:
                _check()
                while index < len(sources) and len(window) < workers and sizes[index] is not None:
                    window.append((sources[index], pool.submit(
                        _decode_one_source, sources[index], scale_factor, should_cancel, allow_transparent_png, tiff_workers=1)))
                    index += 1
                if not window:
                    yield _decode_one_source(sources[index], scale_factor, should_cancel, allow_transparent_png)
                    index += 1
                    continue
                for _, pending_f in window:
                    if pending_f.done() and pending_f.exception() is not None:
                        pending_f.result()
                future = window.popleft()[1]
                _wait_future(future, lambda: should_cancel is not None and should_cancel())
                result = future.result()
                _check()
                yield result
                del future, result
        finally:
            for _path, future in window:
                future.cancel()
            window.clear()


def drop_companion_jpegs(image_files: List[Tuple[str, str]]) -> List[Tuple[str, str]]:
    def key_for(n, p):
        return os.path.normcase(os.path.dirname(os.path.abspath(p))), os.path.splitext(n)[0].lower()
    raw_stems = {key_for(n, p) for n, p in image_files if is_raw_source(p)}
    if not raw_stems:
        return image_files
    return [(n, p) for n, p in image_files if not (os.path.splitext(n)[1].lower() in _JPEG_EXTENSIONS and key_for(n, p) in raw_stems)]


def drop_companion_jpeg_paths(paths: List[str]) -> List[str]:
    return [p for _, p in drop_companion_jpegs([(os.path.basename(p), p) for p in paths])]


class ImageStackLoader:
    """图像栈加载器"""

    SUPPORTED_FORMATS = {'.jpg', '.jpeg', '.jpe', '.jfif', '.png', '.bmp', '.tiff', '.tif', '.webp'}
    if HEIF_AVAILABLE:
        SUPPORTED_FORMATS |= {'.heic', '.heif'}
    if RAWPY_AVAILABLE:
        SUPPORTED_FORMATS |= RAW_FORMATS
    from core.video_import import SUPPORTED_VIDEO_FORMATS as _VIDEO_FORMATS
    SUPPORTED_VIDEO_FORMATS = set(_VIDEO_FORMATS)

    def __init__(self):
        self.image_paths, self.images = [], []
        self.thumbnail_size = (600, 400)
        self.px_size_um = self.progress_callback = self.last_load_outcome = None
        self.source_icc_profile = self.source_exif = b""
        self.source_icc_profiles = self.source_exifs = ()
        self.should_cancel = lambda: False
        self.failed_count = self.skipped_derived_count = 0

    def _fail(self, outcome, message):
        if outcome is not None:
            self.last_load_outcome = outcome
        return False, message, [], []

    def _progress(self, done, total):
        if self.progress_callback is not None:
            self.progress_callback(done, total)

    def _drop_derived_aligned_copies(self, image_files):
        from utils.export_paths import derived_aligned_source
        stems = {os.path.splitext(name)[0].lower() for name, _ in image_files}
        kept = [(n, p) for n, p in image_files if not ((orig := derived_aligned_source(n)) and orig.lower() in stems)]
        self.skipped_derived_count = len(image_files) - len(kept)
        return kept

    def _ensure_first_preview(self, first_frame, future=None):
        try:
            if future is not None:
                future.result()
            else:
                from core.source_frames import ensure_display_preview
                ensure_display_preview(first_frame, should_cancel=self.should_cancel)
            return None
        except InterruptedError:
            return self._fail(None, 'CANCELLED')
        except UnsupportedTransparency:
            from locales import trans
            return self._fail("unsupported_transparency", trans.t('transparent_desktop_unsupported').format(path=first_frame.path))
        except (OSError, ValueError) as exc:
            return self._fail("preview_failed", f'Could not load source preview: {exc}')

    def _commit_stack(self, images, paths, exif, exifs, profiles, px_sizes, *, failed=0, outcome=None):
        self.images, self.image_paths = images, paths
        self.source_exif, self.source_exifs = exif, tuple(exifs)
        self.source_icc_profiles, self.source_icc_profile = tuple(profiles), common_profile_values(profiles)
        self.px_size_um, self.failed_count, self.last_load_outcome = _consistent_px_size_um(px_sizes), failed, outcome

    def load_linear_raw_stack(self, filepaths, scale_factor=1.0, *, thread_count=0,
                              resource_preference="balanced", expected_metadata=None):
        import inspect as py_inspect
        from core.resource_policy import Workload, plan_execution
        from core.source_frames import scan_source
        from locales import trans
        from utils.logging_setup import log_operation
        from utils.scalebar import detect_px_size_um
        self.last_load_outcome = None
        if not (paths := list(filepaths)):
            return self._fail("linear_raw_invalid", trans.t("linear_raw_invalid"))
        images, px_sizes, exifs, metadata = [], [], [], expected_metadata

        def unknown_camera(p):
            return not p.camera_make or not p.camera_model or (p.camera_make, p.camera_model) == ("OpenFocus", "Linear RAW")
        if expected_metadata is not None and unknown_camera(expected_metadata):
            return self._fail("linear_raw_unknown_camera", trans.t("linear_raw_unknown_camera"))
        if self.should_cancel():
            return self._fail(None, 'CANCELLED')
        self._progress(0, len(paths))
        sig_params = py_inspect.signature(scan_source).parameters
        pass_outs = 'metadata_out' in sig_params and 'px_size_out' in sig_params

        def inspect_one(path):
            if self.should_cancel():
                raise InterruptedError('Source manifest cancelled')
            if not is_raw_source(path):
                return None, b"", None
            meta_h, px_h = ([] if pass_outs else None), ([] if pass_outs else None)
            kw = {'linear': True, 'header_only': True, 'should_cancel': self.should_cancel}
            if pass_outs:
                kw['metadata_out'], kw['px_size_out'] = meta_h, px_h
            scanned = scan_source(path, scale_factor, **kw)[0]
            if self.should_cancel():
                raise InterruptedError('Source manifest cancelled')
            return scanned, (meta_h[0][0] if meta_h else _read_safe_exif(path)), (px_h[0] if px_h else detect_px_size_um(path))

        def accept(index, path, fetch_fn):
            nonlocal metadata
            try:
                image, exif_bytes, px_um = fetch_fn()
            except InterruptedError:
                return self._fail(None, 'CANCELLED')
            except MemoryError:
                raise
            except Exception as exc:
                return self._fail(None, 'CANCELLED') if self.should_cancel() else self._fail(
                    "linear_raw_invalid", f"{trans.t('linear_raw_invalid')}\n{path}: {exc}")
            if self.should_cancel():
                return self._fail(None, 'CANCELLED')
            if image is None:
                return self._fail("linear_raw_invalid", trans.t("linear_raw_invalid"))
            profile = image.linear_metadata
            if (expected_metadata is not None or len(paths) > 1) and unknown_camera(profile):
                return self._fail("linear_raw_unknown_camera", f"{trans.t('linear_raw_unknown_camera')}\n{path}")
            if metadata is not None and not linear_raw_metadata_matches(metadata, profile):
                return self._fail("linear_raw_mismatch", f"{trans.t('linear_raw_mismatch')}\n{path}")
            metadata = profile if metadata is None else metadata
            px_sizes.append(px_um)
            exifs.append(exif_bytes)
            images.append(image)
            self._progress(index + 1, len(paths))
            return None
        if len(paths) == 1:
            if (err := accept(0, paths[0], lambda: inspect_one(paths[0]))) is not None:
                return err
        else:
            plan = plan_execution(Workload(algorithm='source_manifest', frames=len(paths), fixed_bytes=0,
                                           per_worker_bytes=64 * 1024 * 1024, outer_tasks=min(4, len(paths))),
                                  preference=resource_preference, user_threads=thread_count)
            try:
                with log_operation('linear_source_manifest', count=len(paths), workers=plan.workers), \
                        ThreadPoolExecutor(max_workers=plan.workers) as pool:
                    for index, (path, future) in enumerate(_iter_ordered_futures(pool, paths, inspect_one, plan.workers, self.should_cancel)):
                        if (err := accept(index, path, future.result)) is not None:
                            return err
            except _DecodeCancelled:
                return self._fail(None, 'CANCELLED')
        if self.should_cancel():
            return self._fail(None, 'CANCELLED')
        if (err := self._ensure_first_preview(images[0])) is not None:
            return err
        if self.should_cancel():
            return self._fail(None, 'CANCELLED')
        self._commit_stack(images, paths, exifs[0] if exifs else _read_safe_exif(paths[0]), exifs, tuple(b'' for _ in images), px_sizes)
        self.linear_dng_metadata = metadata
        return True, f"Loaded {len(images)} image(s)", images, [os.path.basename(p) for p in paths]

    def folder_image_files(self, folder_path: str, exclude_paths=()) -> List[Tuple[str, str]]:
        from utils.path_identity import PathIdentitySet
        excluded = exclude_paths if isinstance(exclude_paths, PathIdentitySet) else PathIdentitySet(exclude_paths)
        with os.scandir(folder_path) as entries:
            files = [(e.name, e.path) for e in entries
                     if os.path.splitext(e.name)[1].lower() in self.SUPPORTED_FORMATS and not e.is_dir() and e.path not in excluded]
        return drop_companion_jpegs(self._drop_derived_aligned_copies(files))

    def load_from_folder(self, folder_path: str, scale_factor: float = 1.0, *,
                         thread_count: int = 0, resource_preference: str = "balanced",
                         exclude_paths=(), filter_paths=None) -> Tuple[bool, str, List[np.ndarray], List[str]]:
        self.failed_count = self.skipped_derived_count = 0
        self.last_load_outcome = None
        if not os.path.isdir(folder_path):
            return self._fail("invalid_directory", "Selected path is not a valid directory")
        image_files = self.folder_image_files(folder_path, exclude_paths)
        if not image_files:
            return self._fail("no_supported_files", "No supported image files found in the folder")
        image_files.sort(key=lambda x: natural_sort_key(x[0]))
        paths = [path for _, path in image_files]
        if filter_paths is not None:
            paths = filter_paths(paths)
            if not paths:
                return self._fail(None, "No file paths provided")
        result = self.load_from_filepaths(paths, scale_factor, thread_count=thread_count, resource_preference=resource_preference)
        if result[0] and self.skipped_derived_count:
            return True, result[1] + f" (skipped {self.skipped_derived_count} aligned copies)", result[2], result[3]
        return result

    def load_from_video(self, video_path: str, scale_factor: float = 1.0) -> Tuple[bool, str, List[np.ndarray], List[str]]:
        from core.video_import import video_failure_outcome
        self.last_load_outcome = None
        loaded_images = []
        ok, message = self._decode_video(video_path, scale_factor, lambda f: loaded_images.append(store_frame(f)))
        if not ok:
            return self._fail(None if message == 'CANCELLED' else video_failure_outcome(message), message)
        return True, message, loaded_images, self._set_video_frames(video_path, loaded_images)

    def _decode_video(self, video_path, scale_factor, append_frame):
        if not os.path.isfile(video_path):
            return False, "Video file does not exist"
        if (ext := os.path.splitext(video_path)[1].lower()) not in self.SUPPORTED_VIDEO_FORMATS:
            return False, f"Unsupported video format: {ext}"
        cap, frame_index = cv2.VideoCapture(video_path), 0
        try:
            if not cap.isOpened():
                return False, "Failed to open video file"
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            self._progress(0, total_frames)
            while True:
                if self.should_cancel():
                    return False, 'CANCELLED'
                ret, frame = cap.read()
                if not ret:
                    break
                append_frame(_downscale_page(frame, scale_factor))
                frame_index += 1
                self._progress(frame_index, total_frames)
        finally:
            cap.release()
        if self.should_cancel():
            return False, 'CANCELLED'
        if not frame_index:
            return False, "No frames could be extracted from the video"
        return True, f"Loaded {frame_index} frame(s) from video" + (f" (expected: {total_frames})" if 0 < frame_index < total_frames else "")

    def _set_video_frames(self, video_path, loaded_images):
        count = len(loaded_images)
        video_name = os.path.splitext(os.path.basename(video_path))[0]
        empty = (b"",) * count
        self._commit_stack(loaded_images, [os.path.abspath(video_path)] * count, b"", empty, empty, ())
        self.linear_dng_metadata = None
        return [f"{video_name}_frame_{i:04d}.png" for i in range(count)]

    def is_video_file(self, filepath: str) -> bool:
        return os.path.splitext(filepath)[1].lower() in self.SUPPORTED_VIDEO_FORMATS

    def load_from_filepaths(self, filepaths: list[str], scale_factor: float = 1.0, *,
                            thread_count: int = 0, resource_preference: str = "balanced"):
        from core.resource_policy import cpu_capacity, probe_resources, ram_budget
        from core.source_frames import _PREVIEW_WORKING_BYTES, ensure_display_preview, scan_source
        from utils.logging_setup import log_operation
        from utils.scalebar import detect_px_size_um
        self.last_load_outcome = None
        if not (sources := _collapse_repeats(list(filepaths))):
            return self._fail("no_file_paths", "No file paths provided")
        images, names, paths, px_sizes, exifs, profiles, failed, exif = [], [], [], [], [], [], 0, b""
        snapshot = probe_resources()
        workers = max(1, min(len(sources), 8, int(thread_count or 8),
                             cpu_capacity(snapshot, resource_preference), ram_budget(snapshot) // _PREVIEW_WORKING_BYTES))
        stop_scans = Event()

        def scan_cancelled():
            return stop_scans.is_set() or self.should_cancel()

        def inspect(path):
            if scan_cancelled():
                raise _DecodeCancelled()
            metadata, px_holder = [], []
            try:
                frames = scan_source(path, scale_factor, header_only=True, should_cancel=scan_cancelled,
                                     metadata_out=metadata, px_size_out=px_holder)
                if len(metadata) != len(frames):
                    metadata = _frame_metadata(path, frames, scan_cancelled)
                return (frames, metadata, px_holder[0] if px_holder else detect_px_size_um(path)), None
            except (SourceExifTooLarge, _DecodeCancelled, MemoryError):
                raise
            except Exception as exc:
                return ([], [], None), exc
        self._progress(0, len(sources))
        with log_operation('source_manifest', count=len(sources), preview_threads=workers), ThreadPoolExecutor(max_workers=workers) as pool:
            first_preview_future = None
            try:
                for done, (path, future) in enumerate(_iter_ordered_futures(pool, sources, inspect, workers, self.should_cancel), 1):
                    (frames, metadata, px_um), error = future.result()
                    if error is not None:
                        if isinstance(error, InterruptedError):
                            return self._fail(None, 'CANCELLED')
                        if isinstance(error, UnsupportedTransparency):
                            from locales import trans
                            return self._fail("unsupported_transparency", trans.t('transparent_desktop_unsupported').format(path=path))
                        failed += 1
                        get_logger(__name__).warning('Source preview failed path=%s: %s', path, error)
                    elif frames:
                        for frame_exif, frame_icc in metadata:
                            exif = exif or frame_exif
                            exifs.append(frame_exif)
                            profiles.append(frame_icc)
                        px_sizes.append(px_um)
                        stem = os.path.splitext(os.path.basename(path))[0]
                        images.extend(frames)
                        paths.extend([path] * len(frames))
                        names.extend(f'{stem}_page_{i + 1:03d}.tif' if len(frames) > 1 else os.path.basename(path) for i in range(len(frames)))
                        if first_preview_future is None and workers >= 2 and done < len(sources) and not getattr(images[0], 'raw_sensor_shape', ()):
                            first_preview_future = pool.submit(ensure_display_preview, images[0], should_cancel=scan_cancelled)
                    self._progress(done, len(sources))
                if first_preview_future is not None:
                    _wait_future(first_preview_future, self.should_cancel)
            except _DecodeCancelled:
                return self._fail(None, 'CANCELLED')
            finally:
                stop_scans.set()
                if first_preview_future is not None:
                    first_preview_future.cancel()
        if not images:
            self.failed_count = failed
            return self._fail("no_images_loaded", 'Could not load any image files')
        if self.should_cancel():
            return self._fail(None, 'CANCELLED')
        if (err := self._ensure_first_preview(images[0], first_preview_future)) is not None:
            return err
        if self.should_cancel():
            return self._fail(None, 'CANCELLED')
        self._commit_stack(images, paths, exif, exifs, profiles, px_sizes, failed=failed, outcome=("partial_decode" if failed else None))
        return True, f'Loaded {len(images)} image(s)' + (f' (failed: {failed})' if failed else ''), images, names

    def create_pixmaps(self, images: List[np.ndarray], max_size: Tuple[int, int] = (800, 600)) -> list:
        return [self._cv_to_pixmap(img, max_size) for img in images]

    def _prepare_display_img(self, img: np.ndarray, max_size: Tuple[int, int]):
        from core.source_frames import display_image
        img = display_image(img)
        if img.ndim == 3 and img.shape[2] == 4:
            from utils.image_utils import composite_transparent_for_display
            img = composite_transparent_for_display(img)
        h, w = img.shape[:2]
        if h <= 0 or w <= 0:
            raise ValueError(f"Invalid image dimensions: {w}x{h}")
        scale = min(max_size[0] / w, max_size[1] / h)
        return cv2.resize(img, (max(1, int(w * scale)), max(1, int(h * scale))), interpolation=cv2.INTER_AREA) if scale < 1.0 else img

    def create_thumbnails(self, images: List[np.ndarray], thumb_size: int = 40) -> list:
        from core.source_frames import preview_ready
        thumbnails = []
        for img in images:
            if not preview_ready(img):
                from PyQt6.QtGui import QPixmap
                thumbnails.append(QPixmap())
            else:
                thumbnails.append(self._cv_to_pixmap(to_display_uint8(self._prepare_display_img(img, (thumb_size, thumb_size))), (thumb_size, thumb_size)))
        return thumbnails

    def _cv_to_pixmap(self, cv_img: np.ndarray, max_size: Optional[Tuple[int, int]] = None):
        from core.source_frames import display_image
        from utils.image_utils import cv2_to_pixmap
        return cv2_to_pixmap(self._prepare_display_img(cv_img, max_size) if max_size is not None else display_image(cv_img))

    def get_image_info(self, index: int) -> dict:
        if not self.images or index < 0 or index >= len(self.images):
            return {}
        img, path = self.images[index], (self.image_paths[index] if index < len(self.image_paths) else "")
        return {'index': index, 'path': path, 'filename': os.path.basename(path) if path else "",
                'shape': img.shape, 'size': f"{img.shape[1]}x{img.shape[0]}",
                'channels': img.shape[2] if len(img.shape) > 2 else 1, 'dtype': img.dtype}

    @staticmethod
    def missing_timestamps(images_with_times: list) -> int:
        return sum(1 for item in images_with_times if item[2] is None)

    def get_image_timestamp(self, filepath: str) -> Optional[float]:
        if not PIL_AVAILABLE:
            return None
        if is_raw_source(filepath):
            from utils.raw_exif import read_raw_timestamp
            if (ts := read_raw_timestamp(filepath)) is not None:
                return ts
        try:
            with PILImage.open(filepath) as img:
                exif_data = read_image_exif(img)
                dto = exif_data.get_ifd(0x8769).get(36867) or exif_data.get(36867)
                if isinstance(dto, str) and dto:
                    return datetime.strptime(dto, '%Y:%m:%d %H:%M:%S').timestamp()
        except (OSError, ValueError, TypeError, AttributeError, KeyError, EOFError):
            pass
        return None

    def load_images_with_timestamps(self, folder_path: str, sort_by: str = 'filename', scale_factor: float = 1.0, *,
                                    thread_count: int = 0, resource_preference: str = "balanced", exclude_paths=()):
        ok, message, images, filenames = self.load_from_folder(
            folder_path, scale_factor, thread_count=thread_count, resource_preference=resource_preference, exclude_paths=exclude_paths)
        if not ok:
            return ok, message, [], []
        timestamps = {path: self.get_image_timestamp(path) for path in dict.fromkeys(self.image_paths)}
        data = list(zip(self.image_paths, images, (timestamps[p] for p in self.image_paths), filenames, self.source_exifs))
        data.sort(key=(lambda it: (it[2] is None, it[2] or 0, natural_sort_key(it[3]))) if sort_by == 'timestamp' else (lambda it: natural_sort_key(it[3])))
        return True, message, data, [item[3] for item in data]

    def split_by_count(self, images_with_times: List[Tuple[str, np.ndarray, Optional[float]]], count_per_stack: int):
        try:
            n = max(1, int(round(float(count_per_stack))))
        except (TypeError, ValueError):
            n = 1
        return [images_with_times[i:i + n] for i in range(0, len(images_with_times), n)]

    def split_by_time_threshold(self, images_with_times: list, threshold_seconds: float) -> list:
        try:
            thresh = float(threshold_seconds)
            thresh = 1.0 if thresh <= 0 else thresh
        except (TypeError, ValueError):
            thresh = 1.0
        stacks, current = [], []
        for i, item in enumerate(images_with_times):
            ts, prev_ts = item[2], (images_with_times[i - 1][2] if i else None)
            if i and (ts is None or prev_ts is None or ts - prev_ts > thresh):
                if current:
                    stacks.append(current)
                current = [item]
            else:
                current.append(item)
        return stacks + ([current] if current else [])

    def split_adaptive(self, images_with_times: list, *, descriptors=None, thread_count: int = 0, progress_callback=None) -> list:
        from core.adaptive_split import split_entries_adaptive
        return split_entries_adaptive(images_with_times, descriptors=descriptors, thread_count=thread_count,
                                      should_cancel=self.should_cancel, progress_callback=progress_callback)[0]

    def get_stack_info(self, stacks: List[List[Tuple[str, np.ndarray, Optional[float]]]]) -> List[Dict[str, Any]]:
        info_list = []
        for i, stack in enumerate(stacks):
            h, w = stack[0][1].shape[:2]
            times = [item[2] for item in stack if item[2] is not None]
            time_range = f"{datetime.fromtimestamp(min(times)).strftime('%H:%M:%S')}-{datetime.fromtimestamp(max(times)).strftime('%H:%M:%S')}" if times else "Unknown"
            info_list.append({'stack_index': i, 'name': f"Stack {i + 1}", 'count': len(stack), 'resolution': f"{w}x{h}", 'time_range': time_range})
        return info_list
