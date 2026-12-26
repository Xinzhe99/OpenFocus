"""Source-safe conversion with bounded resource admission and atomic outputs."""
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from contextlib import ExitStack
import errno
import inspect
from itertools import chain, islice
import math
import operator
import os
from pathlib import Path
from shutil import disk_usage
import struct
from threading import Event

import cv2
import numpy as np
from PIL import Image
from threadpoolctl import threadpool_limits
import tifffile

from core import image_loader, resource_policy
from locales import trans
from utils.image_utils import export_exif, imwrite_auto, read_image_exif, to_display_uint8
from utils.logging_setup import get_logger, log_action, log_operation
from utils.memory import InsufficientMemoryError, available_memory_bytes

INPUT_EXTENSIONS = image_loader.RAW_FORMATS | {
    '.jpg', '.jpeg', '.jpe', '.jfif', '.png', '.tif', '.tiff', '.bmp', '.webp', '.heic', '.heif',
}
OUTPUT_EXTENSIONS = {'DNG': '.dng', 'JPEG': '.jpg', 'PNG': '.png', 'TIFF': '.tif', 'BMP': '.bmp', 'WebP': '.webp'}
DEFAULT_OUTPUT_FORMAT = 'PNG'
OUTPUT_FORMAT_ORDER = ('PNG', 'JPEG', 'TIFF', 'BMP', 'WebP', 'DNG')
_FORMAT_ALIASES = {'.jpeg': '.jpg', '.jpe': '.jpg', '.jfif': '.jpg', '.tiff': '.tif'}
_WINDOWS_DEVICES = {'CON', 'PRN', 'AUX', 'NUL', 'CONIN$', 'CONOUT$'} | {
    prefix + n for prefix in ('COM', 'LPT') for n in '123456789¹²³'}


def _is_tiff_suffix(path):
    return Path(path).suffix.lower() in ('.tif', '.tiff')


def _is_multipage_tiff(path):
    return _is_tiff_suffix(path) and not image_loader._is_dng_tiff(path)


def _raw_cfg(raw_settings):
    from core.raw_develop import RawDevelopSettings, load_raw_develop_settings
    return raw_settings.normalized() if isinstance(raw_settings, RawDevelopSettings) else load_raw_develop_settings()


def same_output_format(source, ext):
    """Compare file formats, including JPEG aliases and DNGs named .tif."""
    suffix, target = Path(source).suffix.lower(), _FORMAT_ALIASES.get(ext.lower(), ext.lower())
    if suffix in ('.tif', '.tiff') and target in ('.tif', '.dng') and image_loader._is_dng_tiff(source):
        suffix = '.dng'
    return _FORMAT_ALIASES.get(suffix, suffix) == target


def _validate_component(name):
    device = name.partition('.')[0].rstrip(' ').upper()
    if (not name or name.endswith((' ', '.')) or device in _WINDOWS_DEVICES
            or any(c in '<>:"/\\|?*' or ord(c) < 32 for c in name)
            or len(name.encode('utf-16-le')) > 510):
        raise ValueError(f"{trans.t('batch_path_invalid')} {name}")


def output_directory(source, mode, value=None):
    """Resolve a destination without creating it (also used by the UI preview)."""
    destination = _output_path(source, mode, value)
    _check_output_directory(destination)
    return os.fspath(destination)


def _output_path(source, mode, value):
    if mode == 'custom':
        if not value or not os.fspath(value).strip():
            raise ValueError(trans.t('converter_required'))
        path = Path(value)
        if ((path.drive and not path.is_absolute())
                or os.fspath(path).upper().startswith(('\\\\.\\', '\\\\?\\GLOBALROOT\\'))):
            raise ValueError(f"{trans.t('batch_path_invalid')} {path}")
        for component in (path.parts[1:] if path.anchor else path.parts):
            if component != '..':
                _validate_component(component)
        return Path(os.path.abspath(path))
    parent = Path(os.path.abspath(source)).parent
    if mode == 'same':
        return parent
    if mode in ('sibling', 'subfolder'):
        component = os.fspath(value) if value else ('_converted' if mode == 'sibling' else 'OpenFocus_Output')
        _validate_component(component)
        if mode == 'sibling':
            component = parent.name + component
            _validate_component(component)
            parent = parent.parent
        return parent / component
    raise ValueError(f"{trans.t('batch_path_invalid')} {mode}")


def _check_output_directory(destination):
    ancestor = destination
    while not os.path.lexists(ancestor) and ancestor != ancestor.parent:
        ancestor = ancestor.parent
    if not ancestor.is_dir():
        raise ValueError(f"{trans.t('batch_path_invalid')} {ancestor}")


def _resize_options(ext, max_edge, scale):
    options = {}
    if max_edge is not None:
        if not isinstance(max_edge, int) or isinstance(max_edge, bool) or max_edge < 1:
            raise ValueError(trans.t('converter_size_invalid'))
        options['max_edge'] = max_edge
    if not isinstance(scale, (int, float)) or isinstance(scale, bool) or not 0 < scale <= 1:
        raise ValueError(trans.t('converter_size_invalid'))
    if scale != 1:
        options['scale'] = scale
    if options and ext == '.dng':
        raise ValueError(trans.t('converter_dng_original_size'))
    return options


def _target_size(width, height, max_edge, scale):
    longest = max(width, height)
    if max_edge is not None and max_edge < longest:
        scale = min(scale, max_edge / longest)
    return max(1, round(width * scale)), max(1, round(height * scale))


def _unchanged(source, ext, max_edge, scale, cancelled):
    if not same_output_format(source, ext):
        return False
    if ext in ('.tif', '.dng'):
        with tifffile.TiffFile(source) as tif:
            if tif.is_dng or ext == '.dng':
                return bool(tif.is_dng) and ext == '.dng'
            from core._source_frame_tiff import is_tiff_auxiliary_page
            primary, found_page = None, False
            for index, page in enumerate(tif.pages):
                if cancelled():
                    raise InterruptedError()
                if is_tiff_auxiliary_page(page, primary, page_index=index):
                    continue
                if primary is None:
                    primary = page
                found_page = True
                if max_edge is None and scale == 1:
                    return True
                size = (page.imagewidth, page.imagelength)
                if _target_size(*size, max_edge, scale) != size:
                    return False
            return found_page
    with Image.open(source) as header:
        return (Image.registered_extensions().get(ext) == header.format
                and _target_size(*header.size, max_edge, scale) == header.size)


def _resize_pixels(pixels, max_edge, scale):
    height, width = pixels.shape[:2]
    size = _target_size(width, height, max_edge, scale)
    if size == (width, height):
        return pixels
    if pixels.ndim != 3 or pixels.shape[2] != 4 or not image_loader._has_transparency(pixels):
        return cv2.resize(pixels, size, interpolation=cv2.INTER_AREA)
    weighted = pixels.astype(np.float32)
    weighted[..., :3] *= weighted[..., 3:4]
    reduced = cv2.resize(weighted, size, interpolation=cv2.INTER_AREA)
    del weighted
    alpha = reduced[..., 3:4]
    np.divide(reduced[..., :3], alpha, out=reduced[..., :3], where=alpha != 0)
    np.rint(reduced, out=reduced)
    np.clip(reduced, 0, np.iinfo(pixels.dtype).max, out=reduced)
    return reduced.astype(pixels.dtype)


def _iter_tiff_ifds(tif):
    stack = list(reversed(tif.pages))
    while stack:
        ifd = stack.pop()
        yield ifd
        if (subpages := getattr(ifd, 'pages', None)):
            stack.extend(reversed(subpages))


def _probe_raw_dng_header(path) -> tuple[bool, bool]:
    suffix = Path(path).suffix.lower()
    if suffix == '.x3f':
        return False, False
    try:
        if suffix == '.raf':
            from utils.linear_dng import _raf_header_identity
            if _raf_header_identity(path) is not None:
                return False, True
        with tifffile.TiffFile(path) as tif:
            if tif.is_dng:
                return True, False
            has_cfa = False
            for ifd in _iter_tiff_ifds(tif):
                raw_photo = getattr(ifd, 'photometric', None)
                photometric = getattr(raw_photo, 'value', raw_photo)
                if photometric == 34892:
                    return False, False
                tags = getattr(ifd, 'tags', None)
                if int(getattr(ifd, 'samplesperpixel', 1) or 1) == 1 and (
                        photometric == 32803 or (tags is not None and 33421 in tags)):
                    has_cfa = True
            return False, has_cfa
    except (OSError, ValueError, tifffile.TiffFileError):
        return False, False


def estimate_job(path, page=0, ext=None):
    """Read headers only, including the full sensor bounds before RAW unpack."""
    if image_loader.is_raw_source(path):
        compressed = os.path.getsize(path)
        existing_dng, is_cfa = _probe_raw_dng_header(path) if ext == '.dng' else (False, False)
        if existing_dng:
            return 64 * 1024**2, compressed + 1024**2
        try:
            with image_loader.rawpy.RawPy() as raw:
                raw.open_file(os.fspath(path))
                width, height = raw.sizes.raw_width, raw.sizes.raw_height
                if width <= 0 or height <= 0:
                    raise ValueError('Invalid image dimensions.')
                if ext == '.dng' and is_cfa:
                    cdesc, ncolors = getattr(raw, 'color_desc', None), getattr(raw, 'num_colors', None)
                    if (cdesc is not None and not cdesc) or (ncolors is not None and int(ncolors) not in (1, 3, 4)):
                        is_cfa = False
        except (InterruptedError, MemoryError):
            raise
        except Exception:
            # LibRaw cannot unpack this RAW variant; admission falls back to
            # the embedded preview bounds (the decode fallback below produces
            # the same pixels). DNG output needs sensor data, so it stays strict.
            if ext == '.dng':
                raise
            preview = _embedded_raw_full_bgr(path)
            if preview is None:
                raise
            width, height = int(preview.shape[1]), int(preview.shape[0])
            del preview
        if ext == '.dng':
            pixels = width * height
            if is_cfa:
                return pixels * 4 + compressed + width * min(height, 128) * 2 + 96 * 1024**2, pixels * 2 + 4 * 1024**2
            return pixels * 20 + compressed * 2, pixels * 6 + 16 * 1024**2
        if ext == '.jpg':
            return width * height * 32 + compressed * 2, width * height * 16 + 64 * 1024 * 1024
        return _image_requirements(width, height, compressed)
    if _is_tiff_suffix(path):
        with tifffile.TiffFile(path) as tif:
            _, entry = next(islice(image_loader.tiff_source_pages(tif), page, None))
            return _tiff_requirements(path, entry)
    width, height = image_loader.source_dimensions(path, page)
    return _image_requirements(width, height, os.path.getsize(path))


def _image_requirements(width, height, compressed):
    if width <= 0 or height <= 0:
        raise ValueError('Invalid image dimensions.')
    return width * height * 64 + compressed * 2, width * height * 16 + 64 * 1024 * 1024


def _tiff_requirements(path, page):
    image_loader.validate_tiff_page(path, page)
    width, height, samples = int(page.imagewidth), int(page.imagelength), int(page.samplesperpixel)
    shape, lzw, planar = tuple(int(n) for n in page.shape), page.compression.name == 'LZW', int(page.planarconfig or 1) == 2
    expected = (height, width) if samples == 1 else (height, width, samples)
    if (width <= 0 or height <= 0 or samples not in (1, 3, 4)
            or (shape != expected and not (lzw and planar and shape == (samples, height, width)))
            or (samples == 1 and page.photometric.name not in ('MINISBLACK', 'PALETTE'))):
        raise ValueError('Unsupported TIFF page layout or color space.')
    if samples in (3, 4) and page.photometric.name != 'RGB':
        raise ValueError('Unsupported TIFF color space or layout.')
    if samples == 4 and (lzw or not page.extrasamples or page.extrasamples[0].name != 'UNASSALPHA'):
        raise ValueError('Unsupported TIFF alpha representation.')
    pixel_bytes = math.prod(shape) * np.dtype(page.dtype).itemsize
    ram, disk = _image_requirements(width, height, sum(page.databytecounts))
    return max(ram, pixel_bytes * 4 + sum(page.databytecounts) * 2), disk


def _estimate_source(path, cancelled, ext=None):
    def check_cancel():
        if cancelled():
            raise InterruptedError('Conversion cancelled during source admission')

    check_cancel()
    if _is_tiff_suffix(path):
        with tifffile.TiffFile(path) as tif:
            if not tif.is_dng:
                from core._source_frame_tiff import iter_tiff_source_pages
                count = need_ram = need_disk = 0
                entries = iter_tiff_source_pages(tif.pages)
                while True:
                    check_cancel()
                    try:
                        _, entry = next(entries)
                    except StopIteration:
                        break
                    check_cancel()
                    ram, disk = _tiff_requirements(path, entry)
                    need_ram, need_disk, count = max(need_ram, ram), max(need_disk, disk), count + 1
                check_cancel()
                if not count:
                    raise ValueError('TIFF contains no pages.')
                return count, need_ram, need_disk
    check_cancel()
    ram, disk = estimate_job(path, 0, ext)
    check_cancel()
    return 1, ram, disk


def _admit(path, page, output_dir, ext=None):
    estimate, disk = estimate_job(path, page, ext)
    available = available_memory_bytes()
    if not available:
        raise InsufficientMemoryError(trans.t('converter_memory_unknown'))
    if estimate > available // 2:
        raise InsufficientMemoryError(trans.t('converter_memory_error'))
    if disk_usage(output_dir).free < disk:
        raise OSError(trans.t('converter_space_error'))


def _decode_tiff(path, page, physical_page, p):
    _tiff_requirements(path, p)
    if p.photometric.name == 'PALETTE':
        return image_loader.decode_indexed_tiff_page(p)
    planar_lzw_16 = (p.compression.name == 'LZW' and p.samplesperpixel == 3
                     and int(p.planarconfig or 1) == 2 and p.dtype == np.uint16)
    opencv_page = p.compression.name == 'LZW' and not planar_lzw_16
    if opencv_page:
        encoded = np.memmap(path, dtype=np.uint8, mode='r')
        try:
            ok, decoded = cv2.imdecodemulti(encoded, cv2.IMREAD_UNCHANGED, range=(physical_page, physical_page + 1))
        finally:
            del encoded
        if not ok or len(decoded) != 1:
            raise ValueError(f'Could not decode TIFF page {page + 1}.')
        a = decoded[0]
    else:
        a = p.asarray(out='memmap' if p.is_memmappable else None, maxworkers=1)
        if planar_lzw_16:
            a = np.moveaxis(a, 0, -1)
    orientation = int(p.tags['Orientation'].value) if 'Orientation' in p.tags else 1
    if a.dtype not in (np.uint8, np.uint16):
        raise ValueError('Only 8-bit and 16-bit integer TIFF pages are supported.')
    if p.samplesperpixel in (3, 4):
        if a.ndim != 3 or a.shape[-1] != p.samplesperpixel:
            raise ValueError('Unsupported TIFF color space or layout.')
        if not opencv_page:
            a = cv2.cvtColor(a, cv2.COLOR_RGBA2BGRA if a.shape[-1] == 4 else cv2.COLOR_RGB2BGR)
    elif a.ndim != 2:
        raise ValueError('Unsupported TIFF page layout or color space.')
    transform = None if opencv_page else image_loader._EXIF_TRANSFORMS.get(orientation)
    return np.ascontiguousarray(transform(a) if transform else a)


def _decode_fallback(header, data):
    if header.format == 'PNG' and len(data) > 24 and data[24] == 16:
        import imagecodecs
        image = imagecodecs.png_decode(data)
        if image.ndim == 2:
            return image
        if image.shape[2] == 2:
            return cv2.merge((image[..., 0], image[..., 0], image[..., 0], image[..., 1]))
        return cv2.cvtColor(image, cv2.COLOR_RGBA2BGRA if image.shape[2] == 4 else cv2.COLOR_RGB2BGR)
    if header.mode == 'L' and 'transparency' not in header.info:
        return np.asarray(header)
    alpha = 'A' in header.getbands() or 'transparency' in header.info
    mode = 'RGBA' if alpha else 'RGB'
    return cv2.cvtColor(np.asarray(header if header.mode == mode else header.convert(mode)),
                        cv2.COLOR_RGBA2BGRA if alpha else cv2.COLOR_RGB2BGR)


def _embedded_raw_preview_bgr(path):
    """Preview-sized display BGR pixels from a RAW embedded preview, or None.

    LibRaw-independent (tifffile/container JPEG ranges), for RAW files the
    bundled LibRaw cannot unpack or develop.
    """
    from core.source_frames import _UnavailablePreview, _raw_preview
    try:
        preview = _raw_preview(None, 1, path)
    except (InterruptedError, MemoryError):
        raise
    except Exception:
        get_logger(__name__).debug('Embedded RAW thumbnail failed', exc_info=True)
        return None
    if preview is None or isinstance(preview, _UnavailablePreview):
        return None
    return preview


def _decode_full_embedded_jpeg(encoded):
    """Decode one embedded JPEG at full resolution to BGR, or None."""
    from io import BytesIO
    from PIL import ImageOps
    try:
        with Image.open(BytesIO(encoded)) as image:
            width, height = image.size
            if width <= 0 or height <= 0:
                return None
            resource_policy.require_memory(width * height * 16)
            image = ImageOps.exif_transpose(image)
            return cv2.cvtColor(np.asarray(image.convert('RGB')), cv2.COLOR_RGB2BGR)
    except (InterruptedError, MemoryError):
        raise
    except (OSError, ValueError, Image.DecompressionBombError):
        return None


def _embedded_raw_full_bgr(path):
    """Full-resolution BGR from a RAW embedded JPEG, or None when unavailable.

    Converter fallback for RAW files LibRaw cannot open/develop: cameras
    store a finished JPEG alongside the sensor data, and that JPEG is the
    largest LibRaw-independent rendering available. Falls back to the
    preview-sized rendering when no full JPEG range is exposed.
    """
    for encoded in _embedded_raw_jpegs(path):
        if (image := _decode_full_embedded_jpeg(encoded)) is not None:
            return image
    from core import raw_container_previews as containers
    try:
        with open(path, 'rb') as stream:
            if stream.read(4) == containers.RW2_MAGIC:
                size = os.fstat(stream.fileno()).st_size
                for offset, length in containers.rw2_jpeg_ranges(stream, size, None):
                    if not (0 < length <= 32 * 1024 * 1024 and 0 <= offset <= size - length):
                        continue
                    stream.seek(offset)
                    encoded = stream.read(length)
                    if len(encoded) == length and encoded[:2] == b'\xff\xd8' \
                            and (image := _decode_full_embedded_jpeg(encoded)) is not None:
                        return image
    except (InterruptedError, MemoryError):
        raise
    except OSError:
        pass
    return _embedded_raw_preview_bgr(path)


def _decode(path, page, tiff_page=None, *, max_edge=None, scale=1.0, raw_settings=None):
    ext = Path(path).suffix.lower()
    if tiff_page is not None:
        return _decode_tiff(path, page, *tiff_page)
    if _is_multipage_tiff(path):
        with tifffile.TiffFile(path) as tif:
            return _decode_tiff(path, page, *next(islice(image_loader.tiff_source_pages(tif), page, None)))
    if ext in image_loader.RAW_FORMATS or image_loader._is_dng_tiff(path):
        from core.raw_develop import build_rawpy_postprocess_kwargs, open_raw_with_dng_fallback
        cfg = _raw_cfg(raw_settings)
        try:
            with open_raw_with_dng_fallback(path, cfg, rawpy_module=image_loader.rawpy) as (raw, _opened):
                if (not (sizes := getattr(raw, 'sizes', None))
                        or (width := int(getattr(sizes, 'width', 0) or 0)) <= 0
                        or (height := int(getattr(sizes, 'height', 0) or 0)) <= 0):
                    target, eff_scale = None, float(scale)
                else:
                    aspect = float(getattr(sizes, 'pixel_aspect', 1.0) or 1.0)
                    if aspect < 1:
                        height = round(height / aspect)
                    elif aspect > 1:
                        width = round(width * aspect)
                    if getattr(sizes, 'flip', 0) in (4, 5, 6, 7):
                        width, height = height, width
                    target = _target_size(width, height, max_edge, scale) if (max_edge is not None or scale != 1) else None
                    eff_scale = min(target[0] / width, target[1] / height) if target is not None else float(scale)
                try:
                    half_size = bool(image_loader._raw_half_size(raw, eff_scale))
                except Exception:
                    half_size = False
                cam_wb = getattr(raw, 'camera_whitebalance', None) if cfg.wb_mode == 'custom' else None
                rgb = raw.postprocess(**build_rawpy_postprocess_kwargs(
                    cfg, bps=16, half_size=half_size, camera_wb=cam_wb, rawpy_module=image_loader.rawpy))
        except (InterruptedError, MemoryError):
            raise
        except Exception as exc:
            image = _embedded_raw_full_bgr(path)
            if image is None:
                raise
            log_action('converter.raw_preview_fallback', source=os.fspath(path), error=type(exc).__name__)
            if max_edge is not None or scale != 1:
                image = _resize_pixels(image, max_edge, scale)
        else:
            if target is not None and (rgb.shape[1], rgb.shape[0]) != target:
                rgb = cv2.resize(rgb, target, interpolation=cv2.INTER_AREA)
            if (rgb.ndim == 3 and rgb.shape[2] == 3 and rgb.dtype in (np.uint8, np.uint16)
                    and rgb.flags.c_contiguous and rgb.flags.writeable and hasattr(image_loader, '_exchange_red_blue')):
                image_loader._exchange_red_blue(rgb)
                image = rgb
            else:
                image = image_loader.rgb_to_bgr(rgb)
    elif ext in ('.heic', '.heif'):
        import pillow_heif
        heif = pillow_heif.open_heif(path, convert_hdr_to_8bit=False, bgr_mode=True)
        if heif.premultiplied_alpha:
            raise ValueError('Premultiplied HEIF alpha cannot be preserved safely.')
        width, height = heif.size
        image = image_loader.apply_exif_orientation(path, np.ascontiguousarray(np.asarray(heif)[:height, :width]))
    else:
        with Image.open(path) as header:
            image_loader.validate_pil_header(path, header)
            orientation = int(read_image_exif(header).get(274, 1))
            if header.mode == 'CMYK':
                image = image_loader.cmyk_to_bgr(header, path, header.info.get('icc_profile', b''))
            else:
                data = np.fromfile(path, dtype=np.uint8)
                image = cv2.imdecode(data, cv2.IMREAD_UNCHANGED)
                if image is None:
                    image = _decode_fallback(header, data)
            if (transform := image_loader._EXIF_TRANSFORMS.get(orientation)):
                image = np.ascontiguousarray(transform(image))
    if image is None:
        raise ValueError('Could not decode image.')
    if image.dtype not in (np.uint8, np.uint16):
        raise ValueError('Only 8-bit and 16-bit integer images are supported.')
    return image


def _write(path, pixels, source, page, ext, cancelled=None, tiff_page=None, *, raw_settings=None):
    if pixels.dtype == np.uint16 and ext not in ('.jpg', '.png', '.tif'):
        pixels = to_display_uint8(pixels)
    is_raw = tiff_page is None and image_loader.is_raw_source(source)
    raw_output_color = 'srgb'
    if tiff_page is None:
        exif = image_loader._read_exif_bytes(source) if page == 0 else b''
        if is_raw:
            from core.raw_develop import icc_profile_for_output_color
            raw_output_color = _raw_cfg(raw_settings).output_color
            profile = icc_profile_for_output_color(raw_output_color)
        else:
            profile = image_loader._read_icc_profile(source)
    else:
        exif, profile = image_loader._tiff_page_exif(tiff_page.parent, tiff_page, source), image_loader._tiff_page_profile(source, tiff_page)
    if not exif and page == 0 and Path(source).suffix.lower() in ('.heic', '.heif'):
        try:
            with Image.open(source) as image:
                exif = image.getexif().tobytes()
        except (OSError, ValueError):
            pass
    if (safe := export_exif(exif) if exif else None) and is_raw:
        exif_ifd = safe.get_ifd(0x8769)
        exif_ifd.pop(40961, None) if raw_output_color == 'srgb' else exif_ifd.__setitem__(40961, 0xFFFF)
    params = [cv2.IMWRITE_JPEG_QUALITY, 95] if ext == '.jpg' else []
    if ext == '.jpg' and hasattr(cv2, 'IMWRITE_JPEG_SAMPLING_FACTOR_444'):
        params += [cv2.IMWRITE_JPEG_SAMPLING_FACTOR, cv2.IMWRITE_JPEG_SAMPLING_FACTOR_444]
    if not imwrite_auto(path, pixels, params=params, exif=safe.tobytes() if safe else b'', icc_profile=profile,
                        stream_tiff=ext == '.tif', should_cancel=cancelled, raise_on_error=True):
        raise OSError('Image encoding or writing failed.')


def convert_one(source, output_dir, ext, page=0, pages=1, cancelled=lambda: False, *,
                max_edge=None, scale=1.0, raw_settings=None, _admitted=False, _tiff_page=None):
    """Write one frame, reserving a unique name without touching existing files."""
    options = _resize_options(ext, max_edge, scale)
    if _tiff_page is None and _is_multipage_tiff(source):
        if not _admitted:
            _admit(source, page, output_dir, ext)
        if cancelled():
            raise InterruptedError()
        with tifffile.TiffFile(source) as tif:
            entry = next(islice(image_loader.tiff_source_pages(tif), page, None))
            return convert_one(source, output_dir, ext, page, pages, cancelled,
                               raw_settings=raw_settings, _admitted=True, _tiff_page=entry, **options)
    with log_operation('converter.page', source=os.fspath(source), page=page + 1,
                       pages=pages, format=ext, output_dir=os.fspath(output_dir)) as operation:
        from utils.export_paths import publish_unique
        try:
            if ext not in OUTPUT_EXTENSIONS.values():
                raise ValueError('Unsupported conversion output format')
            if ext == '.dng' and not image_loader.is_raw_source(source):
                raise ValueError('DNG requires camera RAW input; developed images are not sensor RAW')
            if not _admitted:
                _admit(source, page, output_dir, ext)
            if cancelled():
                raise InterruptedError()
            raw_resized = False
            if ext == '.dng':
                pixels = None
            elif image_loader.is_raw_source(source) and 'max_edge' in inspect.signature(_decode).parameters:
                pixels = _decode(source, page, _tiff_page, max_edge=max_edge, scale=scale, raw_settings=raw_settings)
                raw_resized = True
            else:
                pixels = _decode(source, page, _tiff_page)
            if cancelled():
                raise InterruptedError()
            if pixels is not None and pixels.ndim == 3 and pixels.shape[2] == 4 and ext not in ('.png', '.tif'):
                if image_loader._has_transparency(pixels):
                    raise ValueError('This output format cannot safely preserve transparency; choose PNG.')
                pixels = cv2.cvtColor(pixels, cv2.COLOR_BGRA2BGR)
            if options and not raw_resized:
                pixels = _resize_pixels(pixels, max_edge, scale)
            stem = Path(source).stem + (f'_page_{page + 1:04d}' if pages > 1 else '')
            write_params = inspect.signature(_write).parameters

            def write_staged(part):
                if ext == '.dng':
                    from utils.linear_dng import convert_raw_to_dng
                    convert_raw_to_dng(part, source, should_cancel=cancelled)
                else:
                    kw = {'raw_settings': raw_settings} if 'raw_settings' in write_params else {}
                    _write(part, pixels, source, page, ext, cancelled, _tiff_page[1] if _tiff_page else None, **kw)

            destination = publish_unique(os.path.join(output_dir, stem + ext), write_staged, start=1, should_cancel=cancelled)
            log_action('converter.output', source=os.fspath(source), page=page + 1, output=destination, format=ext)
            return destination
        except BaseException as exc:
            from core.registration import RegistrationCancelled
            if isinstance(exc, (InterruptedError, RegistrationCancelled)):
                operation.cancel()
            if isinstance(exc, RegistrationCancelled):
                raise InterruptedError() from exc
            raise


def page_count(path):
    if _is_multipage_tiff(path):
        with tifffile.TiffFile(path) as tif:
            count = sum(1 for _ in image_loader.tiff_source_pages(tif))
            if not count:
                raise ValueError('TIFF contains no pages.')
            return count
    return 1


def _error_text(exc):
    detail = str(exc)
    if isinstance(exc, MemoryError):
        admission = getattr(exc, 'admission', None)
        unknown = (detail == trans.t('converter_memory_unknown')
                   or detail == 'Available physical memory could not be determined'
                   or (isinstance(admission, dict) and admission.get('resource_status') == 'unknown'))
        message = trans.t('converter_memory_unknown' if unknown else 'converter_memory_error')
    elif isinstance(exc, OSError) and exc.errno == errno.ENOSPC:
        message = trans.t('converter_space_error')
    else:
        return detail
    return f'{message} {detail}' if detail and detail != message else message


def _convert_source(index, source, directory, ext, count, cancelled, item, **resize_options):
    from core.registration import RegistrationCancelled
    record = dict(index=index, source=source, status='active', outputs=[], errors=[], stop_reason=None)
    outputs, errors = record['outputs'], record['errors']
    emit = lambda page, status, output=None, error=None: item(dict(
        index=index, page=page, pages=count, completed=len(outputs),
        failed=len(errors), output=output, error=error, status=status))
    with log_operation('converter.item', source=source, format=ext, pages=count) as operation:
        try:
            with ExitStack() as stack:
                tiff = _is_multipage_tiff(source)
                entries = iter(image_loader.tiff_source_pages(stack.enter_context(tifffile.TiffFile(source)))) if tiff else None
                for page in range(count):
                    if cancelled():
                        operation.cancel()
                        break
                    entry = next(entries) if tiff else None
                    if cancelled():
                        if tiff:
                            operation.cancel()
                        break
                    emit(page + 1, 'running')
                    try:
                        output = convert_one(source, directory, ext, page, count, cancelled,
                                             _admitted=True, _tiff_page=entry, **resize_options)
                        outputs.append(output)
                        emit(page + 1, 'running', output=output)
                    except (InterruptedError, RegistrationCancelled):
                        operation.cancel()
                        break
                    except Exception as exc:
                        error = f'{page + 1}/{count}: {_error_text(exc)}'
                        errors.append(error)
                        operation.fail(exc)
                        emit(page + 1, 'running', error=error)
        except (InterruptedError, RegistrationCancelled):
            operation.cancel()
        except Exception as exc:
            errors.append(_error_text(exc))
            operation.fail(exc)
        finished = len(outputs) + len(errors) >= count
        record['status'] = ('success' if len(outputs) == count and not errors
                            else 'partial' if outputs else 'failed' if errors else 'cancelled')
        if not finished and cancelled():
            record['stop_reason'] = 'user_cancel'
        return record


def _native_worker(threads):
    threadpool_limits(limits=threads)


def _fail_record(rec, error, finish):
    rec['status'] = 'failed'
    rec['errors'].append(error)
    finish(rec)


def _resolve_batch_dest(source, record, output_mode, directory, custom_dir, previous, *, recovery_enabled):
    if not recovery_enabled:
        return custom_dir or output_directory(source, output_mode, directory)
    cur_src = os.path.realpath(source)
    if previous and os.path.normcase(cur_src) != os.path.normcase(previous[0]):
        raise ValueError(trans.t('converter_retry_path_changed'))
    record['recovery_paths'] = [cur_src, None]
    destination = _output_path(source, output_mode, directory)
    dest = os.fspath(destination)
    cur_dst = os.path.realpath(dest)
    if previous and previous[1]:
        if os.path.normcase(cur_dst) != os.path.normcase(previous[1]):
            raise ValueError(trans.t('converter_retry_path_changed'))
        dest = cur_dst
    record['recovery_paths'][1] = cur_dst
    _check_output_directory(destination)
    if not os.path.isfile(source):
        raise FileNotFoundError(errno.ENOENT, os.strerror(errno.ENOENT), source)
    return dest


def convert_batch(sources, directory, ext, cancelled, item, progress, *, output_mode='custom',
                  max_edge=None, scale=1.0, skip_same_format=False, recovery_paths=None, raw_settings=None):
    """Publish each input independently, optionally skipping unchanged same-format jobs."""
    from core.registration import RegistrationCancelled
    records = [dict(index=i, source=s, status='pending', outputs=[], errors=[], stop_reason=None)
               for i, s in enumerate(sources)]
    stop, scheduler_error, completed = Event(), None, 0
    stopped = lambda: stop.is_set() or cancelled()

    def finish(record):
        nonlocal completed
        if recovery_paths is not None:
            paths, prev = records[record['index']].get('recovery_paths'), recovery_paths[record['index']]
            record['recovery_paths'] = (prev if prev and prev[1] else paths) or prev
        records[record['index']] = record
        completed += 1
        item(dict(index=record['index'], page=0, pages=0, completed=len(record['outputs']),
                  failed=len(record['errors']), output=None,
                  error=record['errors'][-1] if record['errors'] else None, status=record['status']))
        progress(completed)

    with log_operation('converter.batch', files=len(sources), format=ext, output_dir=directory) as operation:
        try:
            with resource_policy.heavy_job(cancelled):
                if cancelled():
                    raise InterruptedError()
                options, custom_dir, volumes = _resize_options(ext, max_edge, scale), None, {}
                if raw_settings is not None:
                    options['raw_settings'] = raw_settings
                if output_mode == 'custom' and recovery_paths is None:
                    custom_dir = output_directory(None, 'custom', directory)
                    if not skip_same_format:
                        os.makedirs(custom_dir, exist_ok=True)
                        volumes[custom_dir] = os.stat(custom_dir).st_dev
                plan = resource_policy.plan_execution(resource_policy.Workload(
                    fixed_bytes=0, per_worker_bytes=1, outer_tasks=max(1, len(sources))))
                native_threads = plan.native_threads if plan.workers == 1 else 1
                log_action('converter.resources', plan=plan.describe(), budget=plan.ram_budget, native_threads=native_threads)
                previous_threads, heif_options = cv2.getNumThreads(), None
                if any(Path(s).suffix.lower() in ('.heic', '.heif') for s in sources):
                    try:
                        from pillow_heif import options as heif_options
                    except ImportError:
                        pass
                previous_heif = heif_options.DECODE_THREADS if heif_options is not None else None
                try:
                    cv2.setNumThreads(native_threads)
                    if heif_options is not None:
                        heif_options.DECODE_THREADS = native_threads
                    with threadpool_limits(limits=native_threads), ThreadPoolExecutor(
                            max_workers=plan.workers, initializer=_native_worker, initargs=(native_threads,)) as pool:
                        pending, active, next_index, used_ram, used_disk = None, {}, 0, 0, {}
                        while active or next_index < len(records) or pending is not None:
                            try:
                                while not stopped() and len(active) < plan.max_in_flight:
                                    if pending is None:
                                        if next_index >= len(records):
                                            break
                                        index, next_index = next_index, next_index + 1
                                        source = sources[index]
                                        try:
                                            dest = _resolve_batch_dest(
                                                source, records[index], output_mode, directory, custom_dir,
                                                None if recovery_paths is None else recovery_paths[index],
                                                recovery_enabled=recovery_paths is not None)
                                            if skip_same_format and _unchanged(source, ext, max_edge, scale, stopped):
                                                if stopped():
                                                    break
                                                records[index]['status'] = 'skipped'
                                                finish(records[index])
                                                continue
                                            count, ram, disk = _estimate_source(source, stopped, ext)
                                            if stopped():
                                                break
                                            if dest not in volumes:
                                                os.makedirs(dest, exist_ok=True)
                                                volumes[dest] = os.stat(dest).st_dev
                                            pending = (index, source, count, ram, disk, dest, volumes[dest])
                                        except (InterruptedError, RegistrationCancelled):
                                            break
                                        except Exception as exc:
                                            _fail_record(records[index], _error_text(exc), finish)
                                            continue
                                    index, source, count, ram, disk, dest, volume = pending
                                    snapshot = resource_policy.probe_memory()
                                    ceiling = resource_policy.ram_ceiling(snapshot)
                                    free_ram = (min(plan.ram_budget - used_ram, ceiling - used_ram)
                                                if active or ram <= plan.ram_budget else ceiling)
                                    try:
                                        free_disk = disk_usage(dest).free - used_disk.get(volume, 0)
                                    except OSError as exc:
                                        if custom_dir:
                                            raise
                                        _fail_record(records[index], _error_text(exc), finish)
                                        pending = None
                                        continue
                                    if ram > free_ram or disk > free_disk:
                                        if active:
                                            break
                                        reason = ((trans.t('converter_memory_error') if snapshot.ram_known
                                                   else trans.t('converter_memory_unknown'))
                                                  if ram > free_ram else trans.t('converter_space_error'))
                                        _fail_record(records[index], reason, finish)
                                        pending = None
                                        continue
                                    if stopped():
                                        break
                                    future = pool.submit(_convert_source, index, source, dest, ext, count, stopped, item, **options)
                                    records[index]['status'] = 'active'
                                    active[future] = (index, ram, disk, volume)
                                    used_ram += ram
                                    used_disk[volume] = used_disk.get(volume, 0) + disk
                                    pending = None
                            except Exception as exc:
                                scheduler_error = _error_text(exc)
                                operation.fail(exc)
                                stop.set()
                            if not active:
                                if stopped():
                                    break
                                continue
                            done, _ = wait(active, timeout=0.05, return_when=FIRST_COMPLETED)
                            for future in done:
                                index, ram, disk, volume = active.pop(future)
                                used_ram -= ram
                                used_disk[volume] -= disk
                                try:
                                    rec = future.result()
                                except Exception as exc:
                                    rec = records[index]
                                    rec['status'] = 'failed'
                                    rec['errors'].append(_error_text(exc))
                                if scheduler_error and rec['status'] in ('cancelled', 'partial') and rec['stop_reason']:
                                    rec['stop_reason'] = 'scheduler_error'
                                    rec['errors'].append(scheduler_error)
                                    if rec['status'] == 'cancelled':
                                        rec['status'] = 'failed'
                                finish(rec)
                finally:
                    cv2.setNumThreads(previous_threads)
                    if heif_options is not None:
                        heif_options.DECODE_THREADS = previous_heif
        except (InterruptedError, RegistrationCancelled):
            operation.cancel()
        except Exception as exc:
            scheduler_error = _error_text(exc)
            operation.fail(exc)
        for rec in records:
            if rec['status'] == 'pending':
                rec['status'] = 'not_started'
                rec['stop_reason'] = 'scheduler_error' if scheduler_error else 'user_cancel'
                if scheduler_error:
                    rec['errors'].append(scheduler_error)
                finish(rec)
        counts = {s: sum(rec['status'] == s for rec in records)
                  for s in ('success', 'failed', 'partial', 'cancelled', 'not_started')}
        if skip_same_format:
            counts['skipped'] = sum(rec['status'] == 'skipped' for rec in records)
        return dict(items=records, counts=counts, user_cancelled=bool(cancelled()), scheduler_error=scheduler_error)


def _raw_preview_pages(tif, should_cancel=None):
    pending, seen, visited = [(iter(tif.pages), 0)], set(), 0
    while pending and visited < 256:
        if should_cancel is not None and should_cancel():
            raise InterruptedError('Source preview cancelled')
        entries, depth = pending[-1]
        try:
            page = next(entries)
        except StopIteration:
            pending.pop()
            continue
        visited += 1
        if page.offset in seen:
            continue
        seen.add(page.offset)
        yield page
        if depth < 8 and page.pages:
            pending.append((iter(page.pages), depth + 1))


def _tiff_tag_integers(tag):
    if tag is None:
        return None
    try:
        value = tag.value
    except (OSError, TypeError, ValueError, struct.error, tifffile.TiffFileError):
        return None
    if isinstance(value, np.ndarray):
        value = value.ravel().tolist()
    values = value if isinstance(value, (tuple, list)) else (value,)
    if not values:
        return None
    try:
        integers = tuple(operator.index(item) for item in values)
    except TypeError:
        return None
    return None if any(i < 0 for i in integers) else integers


_TIFF_RAW_JPEG_SUFFIXES = frozenset({'.nef', '.nrw', '.arw', '.srf', '.sr2', '.cr2', '.pef', '.srw', '.dng'})


def _embedded_raw_jpegs(path, should_cancel=None):
    def payload(offset, length):
        if should_cancel is not None and should_cancel():
            raise InterruptedError('Source preview cancelled')
        if not (0 < length <= 32 * 1024 * 1024 and 0 <= offset <= os.path.getsize(path) - length):
            return None
        with open(path, 'rb') as stream:
            stream.seek(offset)
            if stream.read(2) != b'\xff\xd8':
                return None
            try:
                resource_policy.require_memory(length * 2)
            except MemoryError:
                return None
            stream.seek(offset)
            encoded = stream.read(length)
        return encoded if len(encoded) == length else None

    suffix = Path(path).suffix.lower()
    if suffix == '.raf':
        with open(path, 'rb') as stream:
            header = stream.read(92)
        if len(header) == 92 and header.startswith(b'FUJIFILMCCD-RAW'):
            if (encoded := payload(*struct.unpack('>II', header[84:92]))) is not None:
                yield encoded
            return
    from core import raw_container_previews as containers
    try:
        with open(path, 'rb') as stream:
            signature, size = stream.read(12), os.fstat(stream.fileno()).st_size
            ranges = (containers.orf_jpeg_ranges(stream, size, should_cancel) if signature[:4] in containers.ORF_MAGIC
                      else containers.cr3_jpeg_ranges(stream, size, should_cancel) if signature[4:12] == b'ftypcrx '
                      else (containers.tiff_raw_jpeg_ranges(path, should_cancel) or None) if suffix in _TIFF_RAW_JPEG_SUFFIXES and signature[:4] in (b'II*\x00', b'MM\x00*')
                      else None)
    except InterruptedError:
        raise
    except OSError:
        return
    if ranges is not None:
        try:
            for offset, length in ranges:
                if (encoded := payload(offset, length)) is not None:
                    yield encoded
        except InterruptedError:
            raise
        except OSError:
            pass
        return
    try:
        with tifffile.TiffFile(path) as tif:
            candidates = sorted(
                _raw_preview_pages(tif, should_cancel),
                key=lambda p: (max(p.imagewidth, p.imagelength) < 768,
                               p.imagewidth * p.imagelength if max(p.imagewidth, p.imagelength) >= 768
                               else -p.imagewidth * p.imagelength))
            seen = set()
            for page in candidates:
                ranges = []
                offsets, lengths = _tiff_tag_integers(page.tags.get(513)), _tiff_tag_integers(page.tags.get(514))
                if offsets is not None and lengths is not None and len(offsets) == len(lengths):
                    ranges.extend(zip(offsets, lengths))
                if page.photometric.name in ('RGB', 'YCBCR') and page.compression.value in (6, 7) and len(page.dataoffsets) == 1:
                    ranges.append((page.dataoffsets[0], page.databytecounts[0]))
                for offset, length in ranges:
                    if (offset, length) in seen:
                        continue
                    seen.add((offset, length))
                    if (encoded := payload(offset, length)) is not None:
                        yield encoded
    except InterruptedError:
        raise
    except (OSError, ValueError, tifffile.TiffFileError):
        return


def thumbnail_rgb(path, size=(96, 72)):
    """Use embedded RAW previews and JPEG decoder scaling; skip giant rasters."""
    def render(image, orientation=None):
        if orientation is None:
            orientation = int(read_image_exif(image).get(274, 1))
        orig_w, orig_h, scratch = image.width, image.height, 0
        if image.format == 'JPEG':
            comps = len(image.getbands())
            if image.info.get('progressive') or image.info.get('progression'):
                scratch = ((orig_w + 7) // 8) * ((orig_h + 7) // 8) * 64 * comps * 2
            scratch += ((orig_w + 15) // 16) * 16 * comps * 64 + 1024 * 1024
            image.draft('RGB', size)
        if image.width * image.height > 4_000_000:
            raise ValueError('No bounded image preview is available')
        resource_policy.require_memory(scratch + image.width * image.height * 16)
        image_loader.validate_pil_header(path, image)
        if image.mode == 'CMYK':
            pixels = image_loader.cmyk_to_bgr(image, path, image.info.get('icc_profile', b''))
            image = Image.fromarray(cv2.cvtColor(pixels, cv2.COLOR_BGR2RGB))
        image.thumbnail(size, Image.Resampling.LANCZOS)
        pixels = np.asarray(image.convert('RGB'))
        transform = image_loader._EXIF_TRANSFORMS.get(orientation)
        return np.ascontiguousarray(transform(pixels) if transform else pixels)

    if image_loader.is_raw_source(path):
        from core.source_frames import _UnavailablePreview, _raw_preview
        try:
            with image_loader.rawpy.RawPy() as raw:
                raw.open_file(os.fspath(path))
                flip = raw.sizes.flip
                pixels = _raw_preview(raw, (1, 2, 4, 3, 5, 8, 6, 7)[flip] if flip in range(8) else 1, path)
        except (InterruptedError, MemoryError):
            raise
        except Exception:
            pixels = _embedded_raw_preview_bgr(path)
            if pixels is None:
                raise
        if isinstance(pixels, _UnavailablePreview):
            raise ValueError('No bounded embedded RAW preview is available')
        return render(Image.fromarray(cv2.cvtColor(to_display_uint8(pixels), cv2.COLOR_BGR2RGB)), orientation=1)
    if _is_tiff_suffix(path):
        with tifffile.TiffFile(path) as tif:
            from core._source_frame_tiff import (is_tiff_auxiliary_page, _matching_tiff_previews,
                                                 _tiff_orientation)
            pages, primary, first, first_index = iter(tif.pages), None, None, None
            for index, page in enumerate(pages):
                if is_tiff_auxiliary_page(page, primary, page_index=index):
                    continue
                primary, first, first_index = page, page, index
                break
            if first is None:
                raise ValueError('No full-resolution TIFF page is available')
            following, pending, next_index = [], next(pages, None), first_index + 1
            while pending is not None:
                nxt = next(pages, None)
                if not is_tiff_auxiliary_page(pending, first, page_index=next_index):
                    break
                if not getattr(pending, 'is_mask', False):
                    following.append(pending)
                if (not getattr(pending, 'is_reduced', False) and not getattr(pending, 'is_mask', False)
                        and nxt is not None and getattr(nxt, 'is_reduced', False)
                        and nxt.imagewidth * pending.imagelength == nxt.imagelength * pending.imagewidth
                        and nxt.imagewidth <= pending.imagewidth and nxt.imagelength <= pending.imagelength):
                    following.pop()
                    break
                pending, next_index = nxt, next_index + 1
            candidates = chain((first,), _matching_tiff_previews(first, following, should_cancel=None))
            small = [p for p in candidates if p.imagewidth * p.imagelength <= 4_000_000 and p.photometric.name in ('RGB', 'MINISBLACK')]
            if not small:
                raise ValueError('No bounded TIFF preview is available')
            page = min(small, key=lambda p: p.imagewidth * p.imagelength)
            ram, _ = _tiff_requirements(path, page)
            resource_policy.require_memory(ram)
            pixels = page.asarray(maxworkers=1)
            if pixels.dtype == np.uint16:
                pixels = (pixels // 257).astype(np.uint8)
            if pixels.dtype != np.uint8:
                raise ValueError('Unsupported TIFF thumbnail representation')
            return render(Image.fromarray(pixels), orientation=_tiff_orientation(first))
    with Image.open(path) as image:
        return render(image)
