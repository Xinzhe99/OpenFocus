"""Source-safe conversion with bounded resource admission and atomic outputs."""
import os
import errno
import inspect
import operator
from shutil import disk_usage
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, wait, FIRST_COMPLETED
import struct
from itertools import chain, islice, takewhile
from contextlib import ExitStack
from threading import Event
import math

from threadpoolctl import threadpool_limits

import cv2
import numpy as np
from PIL import Image
import tifffile

from core import image_loader
from utils.image_utils import imwrite_auto, to_display_uint8, export_exif, read_image_exif
from utils.memory import InsufficientMemoryError, available_memory_bytes
from core import resource_policy
from utils.logging_setup import log_operation, log_action
from locales import trans

INPUT_EXTENSIONS = image_loader.RAW_FORMATS | {'.jpg', '.jpeg', '.jpe', '.jfif', '.png', '.tif', '.tiff', '.bmp', '.webp', '.heic', '.heif'}
OUTPUT_EXTENSIONS = {'DNG': '.dng', 'JPEG': '.jpg', 'PNG': '.png', 'TIFF': '.tif', 'BMP': '.bmp', 'WebP': '.webp'}
# Ordinary formats first: dict order is not a UI default, and DNG is a
# RAW-only conversion target rather than the expected everyday output.
DEFAULT_OUTPUT_FORMAT = 'PNG'
OUTPUT_FORMAT_ORDER = ('PNG', 'JPEG', 'TIFF', 'BMP', 'WebP', 'DNG')
_FORMAT_ALIASES = {'.jpeg': '.jpg', '.jpe': '.jpg', '.jfif': '.jpg', '.tiff': '.tif'}
_WINDOWS_DEVICES = {'CON', 'PRN', 'AUX', 'NUL', 'CONIN$', 'CONOUT$'} | {
    prefix + n for prefix in ('COM', 'LPT') for n in '123456789¹²³'}


def same_output_format(source, ext):
    """Compare file formats, including JPEG aliases and DNGs named .tif."""
    suffix = Path(source).suffix.lower()
    target = _FORMAT_ALIASES.get(ext.lower(), ext.lower())
    if suffix in ('.tif', '.tiff') and target in ('.tif', '.dng'):
        if image_loader._is_dng_tiff(source):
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
        if ((path.drive and not path.is_absolute()) or
                os.fspath(path).upper().startswith(('\\\\.\\', '\\\\?\\GLOBALROOT\\'))):
            raise ValueError(f"{trans.t('batch_path_invalid')} {path}")
        parts = path.parts[1:] if path.anchor else path.parts
        for component in parts:
            if component != '..':
                _validate_component(component)
        destination = Path(os.path.abspath(path))
    else:
        parent = Path(os.path.abspath(source)).parent
        if mode == 'same':
            destination = parent
        elif mode in ('sibling', 'subfolder'):
            component = os.fspath(value) if value else ('_converted' if mode == 'sibling' else 'OpenFocus_Output')
            _validate_component(component)
            if mode == 'sibling':
                component = parent.name + component
                _validate_component(component)
                parent = parent.parent
            destination = parent / component
        else:
            raise ValueError(f"{trans.t('batch_path_invalid')} {mode}")
    return destination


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
    """Use headers only. A resized TIFF job exports every full-resolution page."""
    if not same_output_format(source, ext):
        return False
    if ext in ('.tif', '.dng'):
        with tifffile.TiffFile(source) as tif:
            if tif.is_dng or ext == '.dng':
                return bool(tif.is_dng) and ext == '.dng'
            found_page = False
            for page in tif.pages:
                if cancelled():
                    raise InterruptedError()
                if not page.is_reduced:
                    found_page = True
                    if max_edge is None and scale == 1:
                        return True
                    size = (page.imagewidth, page.imagelength)
                    if _target_size(*size, max_edge, scale) != size:
                        return False
            return found_page
    with Image.open(source) as header:
        # A mislabeled JPEG input may actually be a PNG and needs conversion.
        if Image.registered_extensions().get(ext) != header.format:
            return False
        # Swapping axes for EXIF rotation preserves this comparison.
        return _target_size(*header.size, max_edge, scale) == header.size


def _resize_pixels(pixels, max_edge, scale):
    height, width = pixels.shape[:2]
    size = _target_size(width, height, max_edge, scale)
    if size == (width, height):
        return pixels
    if pixels.ndim != 3 or pixels.shape[2] != 4 or not image_loader._has_transparency(pixels):
        return cv2.resize(pixels, size, interpolation=cv2.INTER_AREA)
    # Filter straight-alpha color in premultiplied space. A transparent
    # pixel's hidden color must not bleed into an adjacent opaque pixel.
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
    """Yield all top-level TIFF IFDs and SubIFDs without decoding pixels."""
    stack = list(reversed(tif.pages))
    while stack:
        ifd = stack.pop()
        yield ifd
        subpages = getattr(ifd, 'pages', None)
        if subpages:
            stack.extend(reversed(subpages))


def _probe_raw_dng_header(path) -> tuple[bool, bool]:
    """Return ``(existing_dng, header_proves_cfa)`` strictly from file headers."""
    suffix = Path(path).suffix.lower()
    if suffix == '.x3f':
        return False, False
    try:
        if suffix == '.raf':
            from utils.linear_dng import _raf_header_identity

            # Native RAF identifies the sensor mosaic outside the TIFF IFDs.
            # RawPy.raw_type and raw_pattern would unpack it before admission.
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
                samples = int(getattr(ifd, 'samplesperpixel', 1) or 1)
                if samples == 1 and (
                    photometric == 32803
                    or (tags is not None and 33421 in tags)
                ):
                    has_cfa = True
            return False, has_cfa
    except (OSError, ValueError, tifffile.TiffFileError):
        return False, False


def estimate_job(path, page=0, ext=None):
    """Read headers only, including the full sensor bounds before RAW unpack."""
    if image_loader.is_raw_source(path):
        compressed = os.path.getsize(path)
        existing_dng = False
        is_cfa = False
        if ext == '.dng':
            existing_dng, is_cfa = _probe_raw_dng_header(path)
            if existing_dng:
                # Original DNGs are copied in 1 MiB chunks. Sensor dimensions
                # must not reserve demosaic buffers for that validated copy.
                return 64 * 1024**2, compressed + 1024**2
        with image_loader.rawpy.RawPy() as raw:
            raw.open_file(os.fspath(path))
            width, height = raw.sizes.raw_width, raw.sizes.raw_height
            if width <= 0 or height <= 0:
                raise ValueError('Invalid image dimensions.')
            if ext == '.dng' and is_cfa:
                cdesc = getattr(raw, 'color_desc', None)
                ncolors = getattr(raw, 'num_colors', None)
                if cdesc is not None and not cdesc:
                    is_cfa = False
                elif ncolors is not None and int(ncolors) not in (1, 3, 4):
                    is_cfa = False
        if ext == '.dng':
            pixels = width * height
            if is_cfa:
                # Converting header-verified CFA RAWs keeps one uint16 sensor
                # plane rather than expanding a full RGB demosaic buffer.
                strip = width * min(height, 128) * 2
                ram = pixels * 4 + compressed + strip + 96 * 1024**2
                return ram, pixels * 2 + 4 * 1024**2
            # Unknown or non-CFA RAW layouts (e.g. sRAW CR2, Foveon, opaque
            # containers) reserve 3-channel LinearRaw capacity conservatively.
            return pixels * 20 + compressed * 2, pixels * 6 + 16 * 1024**2
    elif Path(path).suffix.lower() in ('.tif', '.tiff'):
        with tifffile.TiffFile(path) as tif:
            _, entry = next(islice(image_loader.tiff_source_pages(tif), page, None))
            width, height = entry.imagewidth, entry.imagelength
            compressed = sum(entry.databytecounts)
            return _tiff_requirements(path, entry)
    else:
        width, height = image_loader.source_dimensions(path, page)
        compressed = os.path.getsize(path)
    if image_loader.is_raw_source(path) and ext == '.jpg':
        # LibRaw unpack/demosaic and the 16-bit RGB/BGR buffers coexist.
        # Keep substantial headroom over the measured RAW-to-JPEG peak;
        # other outputs retain the larger generic encoding allowance.
        return width * height * 32 + compressed * 2, width * height * 16 + 64 * 1024 * 1024
    return _image_requirements(width, height, compressed)


def _image_requirements(width, height, compressed):
    if width <= 0 or height <= 0:
        raise ValueError('Invalid image dimensions.')
    return width * height * 64 + compressed * 2, width * height * 16 + 64 * 1024 * 1024


def _tiff_requirements(path, page):
    """Validate the exact converter layout before any pixel allocation."""
    image_loader.validate_tiff_page(path, page)
    width, height = int(page.imagewidth), int(page.imagelength)
    samples = int(page.samplesperpixel)
    shape = tuple(int(n) for n in page.shape)
    lzw = page.compression.name == 'LZW'
    if width <= 0 or height <= 0 or samples not in (1, 3, 4):
        raise ValueError('Unsupported TIFF page layout or color space.')
    expected = (height, width) if samples == 1 else (height, width, samples)
    planar = int(page.planarconfig or 1) == 2
    if shape != expected and not (lzw and planar and shape == (samples, height, width)):
        raise ValueError('Unsupported TIFF page layout or color space.')
    if samples == 1 and page.photometric.name not in ('MINISBLACK', 'PALETTE'):
        raise ValueError('Unsupported TIFF page layout or color space.')
    if samples in (3, 4) and page.photometric.name != 'RGB':
        raise ValueError('Unsupported TIFF color space or layout.')
    if samples == 4 and (lzw or not page.extrasamples or page.extrasamples[0].name != 'UNASSALPHA'):
        raise ValueError('Unsupported TIFF alpha representation.')
    pixel_bytes = math.prod(shape) * np.dtype(page.dtype).itemsize
    ram, disk = _image_requirements(width, height, sum(page.databytecounts))
    return max(ram, pixel_bytes * 4 + sum(page.databytecounts) * 2), disk


def _estimate_source(path, cancelled, ext=None):
    """Walk TIFF headers once, checking cancellation before each page estimate."""
    def check_cancel():
        if cancelled():
            raise InterruptedError('Conversion cancelled during source admission')

    check_cancel()
    if Path(path).suffix.lower() in ('.tif', '.tiff'):
        with tifffile.TiffFile(path) as tif:
            if not tif.is_dng:
                count = need_ram = need_disk = 0
                entries = iter(tif.pages)
                while True:
                    check_cancel()
                    try:
                        entry = next(entries)
                    except StopIteration:
                        break
                    check_cancel()
                    if getattr(entry, 'is_reduced', False):
                        continue
                    ram, disk = _tiff_requirements(path, entry)
                    need_ram, need_disk = max(need_ram, ram), max(need_disk, disk)
                    count += 1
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
            ok, decoded = cv2.imdecodemulti(encoded, cv2.IMREAD_UNCHANGED,
                                             range=(physical_page, physical_page + 1))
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
        # Pillow exposes 16-bit RGB(A) as 8-bit. Use the full-depth decoder.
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
    image = np.asarray(header if header.mode == mode else header.convert(mode))
    return cv2.cvtColor(image, cv2.COLOR_RGBA2BGRA if alpha else cv2.COLOR_RGB2BGR)


def _decode(path, page, tiff_page=None, *, max_edge=None, scale=1.0, raw_settings=None):
    ext = Path(path).suffix.lower()
    if tiff_page is not None:
        return _decode_tiff(path, page, *tiff_page)
    if ext in ('.tif', '.tiff') and not image_loader._is_dng_tiff(path):
        with tifffile.TiffFile(path) as tif:
            physical, entry = next(islice(image_loader.tiff_source_pages(tif), page, None))
            return _decode_tiff(path, page, physical, entry)
    if ext in image_loader.RAW_FORMATS or image_loader._is_dng_tiff(path):
        from core.raw_develop import (
            RawDevelopSettings,
            build_rawpy_postprocess_kwargs,
            load_raw_develop_settings,
            open_raw_with_dng_fallback,
        )

        cfg = (
            raw_settings.normalized()
            if isinstance(raw_settings, RawDevelopSettings)
            else load_raw_develop_settings()
        )
        # Admission already opens this native path, including Unicode names.
        # open_buffer(file) otherwise reads the entire RAW into a Python bytes.
        with open_raw_with_dng_fallback(path, cfg, rawpy_module=image_loader.rawpy) as (raw, _opened):
            sizes = getattr(raw, 'sizes', None)
            width = int(getattr(sizes, 'width', 0) or 0)
            height = int(getattr(sizes, 'height', 0) or 0)
            aspect = float(getattr(sizes, 'pixel_aspect', 1.0) or 1.0)
            if aspect < 1:
                height = round(height / aspect)
            elif aspect > 1:
                width = round(width * aspect)
            if getattr(sizes, 'flip', 0) in (4, 5, 6, 7):
                width, height = height, width
            target = (
                _target_size(width, height, max_edge, scale)
                if width > 0 and height > 0 and (max_edge is not None or scale != 1)
                else None
            )
            eff_scale = (
                min(target[0] / width, target[1] / height)
                if target is not None and width > 0 and height > 0
                else float(scale)
            )
            half_size = False
            try:
                half_size = bool(image_loader._raw_half_size(raw, eff_scale))
            except Exception:
                half_size = False
            cam_wb = getattr(raw, 'camera_whitebalance', None) if cfg.wb_mode == 'custom' else None
            post_kwargs = build_rawpy_postprocess_kwargs(
                cfg,
                bps=16,
                half_size=half_size,
                camera_wb=cam_wb,
                rawpy_module=image_loader.rawpy,
            )
            rgb = raw.postprocess(**post_kwargs)
        if target is not None and (rgb.shape[1], rgb.shape[0]) != target:
            rgb = cv2.resize(rgb, target, interpolation=cv2.INTER_AREA)
        if (rgb.ndim == 3 and rgb.shape[2] == 3
                and rgb.dtype in (np.uint8, np.uint16)
                and rgb.flags.c_contiguous and rgb.flags.writeable
                and hasattr(image_loader, '_exchange_red_blue')):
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
        image = np.ascontiguousarray(np.asarray(heif)[:height, :width])
        image = image_loader.apply_exif_orientation(path, image)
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
            transform = image_loader._EXIF_TRANSFORMS.get(orientation)
            if transform:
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
            from core.raw_develop import (
                RawDevelopSettings,
                icc_profile_for_output_color,
                load_raw_develop_settings,
            )

            cfg = (
                raw_settings.normalized()
                if isinstance(raw_settings, RawDevelopSettings)
                else load_raw_develop_settings()
            )
            raw_output_color = cfg.output_color
            profile = icc_profile_for_output_color(raw_output_color)
        else:
            profile = image_loader._read_icc_profile(source)
    else:
        exif = image_loader._tiff_page_exif(tiff_page.parent, tiff_page, source)
        profile = image_loader._tiff_page_profile(source, tiff_page)
    if not exif and page == 0 and Path(source).suffix.lower() in ('.heic', '.heif'):
        try:
            with Image.open(source) as image:
                exif = image.getexif().tobytes()
        except (OSError, ValueError):
            pass
    safe = export_exif(exif) if exif else None
    if safe and is_raw:
        # LibRaw develops into the selected output color space rather than camera JPEG ColorSpace.
        exif_ifd = safe.get_ifd(0x8769)
        if raw_output_color == 'srgb':
            exif_ifd.pop(40961, None)
        else:
            exif_ifd[40961] = 0xFFFF
    exif = safe.tobytes() if safe else b''
    params = []
    if ext == '.jpg':
        params = [cv2.IMWRITE_JPEG_QUALITY, 95]
        if hasattr(cv2, 'IMWRITE_JPEG_SAMPLING_FACTOR_444'):
            params += [cv2.IMWRITE_JPEG_SAMPLING_FACTOR, cv2.IMWRITE_JPEG_SAMPLING_FACTOR_444]
    if not imwrite_auto(path, pixels, params=params, exif=exif, icc_profile=profile,
                        stream_tiff=ext == '.tif', should_cancel=cancelled, raise_on_error=True):
        raise OSError('Image encoding or writing failed.')


def convert_one(source, output_dir, ext, page=0, pages=1, cancelled=lambda: False, *,
                max_edge=None, scale=1.0, raw_settings=None, _admitted=False, _tiff_page=None):
    """Write one frame, reserving a unique name without touching existing files."""
    options = _resize_options(ext, max_edge, scale)
    if (_tiff_page is None and Path(source).suffix.lower() in ('.tif', '.tiff')
            and not image_loader._is_dng_tiff(source)):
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
            else:
                decode_params = inspect.signature(_decode).parameters
                is_raw = image_loader.is_raw_source(source)
                if is_raw and 'max_edge' in decode_params:
                    pixels = _decode(
                        source,
                        page,
                        _tiff_page,
                        max_edge=max_edge,
                        scale=scale,
                        raw_settings=raw_settings,
                    )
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
                elif 'raw_settings' in write_params:
                    _write(part, pixels, source, page, ext, cancelled,
                           _tiff_page[1] if _tiff_page else None, raw_settings=raw_settings)
                else:
                    _write(part, pixels, source, page, ext, cancelled, _tiff_page[1] if _tiff_page else None)
            destination = publish_unique(os.path.join(output_dir, stem + ext), write_staged,
                                         start=1, should_cancel=cancelled)
            log_action('converter.output', source=os.fspath(source), page=page + 1,
                       output=destination, format=ext)
            return destination
        except BaseException as exc:
            from core.registration import RegistrationCancelled
            if isinstance(exc, (InterruptedError, RegistrationCancelled)):
                operation.cancel()
            if isinstance(exc, RegistrationCancelled):
                raise InterruptedError() from exc
            raise


def page_count(path):
    if Path(path).suffix.lower() in ('.tif', '.tiff') and not image_loader._is_dng_tiff(path):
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
        unknown = (detail == trans.t('converter_memory_unknown') or
                   detail == 'Available physical memory could not be determined' or
                   (isinstance(admission, dict) and admission.get('resource_status') == 'unknown'))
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
    def emit(page, status, output=None, error=None):
        item(dict(index=index, page=page, pages=count, completed=len(outputs),
                  failed=len(errors), output=output, error=error, status=status))
    with log_operation('converter.item', source=source, format=ext, pages=count) as operation:
        try:
            with ExitStack() as stack:
                tiff = (Path(source).suffix.lower() in ('.tif', '.tiff')
                        and not image_loader._is_dng_tiff(source))
                if tiff:
                    tif = stack.enter_context(tifffile.TiffFile(source))
                    entries = iter(image_loader.tiff_source_pages(tif))
                for page in range(count):
                    if cancelled():
                        operation.cancel()
                        break
                    entry = None
                    if tiff:
                        entry = next(entries)
                        if cancelled():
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
        if len(outputs) == count and not errors:
            record['status'] = 'success'
        elif outputs:
            record['status'] = 'partial'
        elif errors:
            record['status'] = 'failed'
        else:
            record['status'] = 'cancelled'
        if not finished and cancelled():
            record['stop_reason'] = 'user_cancel'
        return record


def _native_worker(threads):
    # OpenMP limits are thread-local on some runtimes. Set them in each pool
    # thread too; the owner's context restores process-wide BLAS settings.
    threadpool_limits(limits=threads)


def convert_batch(sources, directory, ext, cancelled, item, progress, *, output_mode='custom',
                  max_edge=None, scale=1.0, skip_same_format=False, recovery_paths=None):
    """Publish each input independently, optionally skipping unchanged same-format jobs."""
    from core.registration import RegistrationCancelled
    records = [dict(index=i, source=source, status='pending', outputs=[], errors=[], stop_reason=None)
               for i, source in enumerate(sources)]
    stop = Event()
    scheduler_error = None
    completed = 0
    def stopped():
        return stop.is_set() or cancelled()
    def finish(record):
        nonlocal completed
        if recovery_paths is not None:
            paths = records[record['index']].get('recovery_paths')
            previous = recovery_paths[record['index']]
            if previous and previous[1]:
                paths = previous
            record['recovery_paths'] = paths or previous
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
                options = _resize_options(ext, max_edge, scale)
                custom_dir = None
                volumes = {}
                if output_mode == 'custom' and recovery_paths is None:
                    custom_dir = output_directory(None, 'custom', directory)
                    if not skip_same_format:
                        os.makedirs(custom_dir, exist_ok=True)
                        volumes[custom_dir] = os.stat(custom_dir).st_dev
                plan = resource_policy.plan_execution(resource_policy.Workload(
                    fixed_bytes=0, per_worker_bytes=1, outer_tasks=max(1, len(sources))))
                native_threads = plan.native_threads if plan.workers == 1 else 1
                log_action('converter.resources', plan=plan.describe(), budget=plan.ram_budget,
                           native_threads=native_threads)
                previous_threads = cv2.getNumThreads()
                heif_options = None
                if any(Path(source).suffix.lower() in ('.heic', '.heif') for source in sources):
                    try:
                        from pillow_heif import options as heif_options
                    except ImportError:
                        pass
                previous_heif_threads = heif_options.DECODE_THREADS if heif_options is not None else None
                try:
                    cv2.setNumThreads(native_threads)
                    if heif_options is not None:
                        heif_options.DECODE_THREADS = native_threads
                    with threadpool_limits(limits=native_threads), ThreadPoolExecutor(
                            max_workers=plan.workers, initializer=_native_worker,
                            initargs=(native_threads,)) as pool:
                        pending, active, next_index = None, {}, 0
                        used_ram = 0
                        used_disk = {}
                        while active or next_index < len(records) or pending is not None:
                            try:
                                while not stopped() and len(active) < plan.max_in_flight:
                                    if pending is None:
                                        if next_index >= len(records):
                                            break
                                        index = next_index
                                        next_index += 1
                                        source = sources[index]
                                        try:
                                            if recovery_paths is None:
                                                dest = custom_dir or output_directory(source, output_mode, directory)
                                            else:
                                                previous = recovery_paths[index]
                                                current_source = os.path.realpath(source)
                                                if previous and os.path.normcase(current_source) != os.path.normcase(previous[0]):
                                                    raise ValueError(trans.t('converter_retry_path_changed'))
                                                records[index]['recovery_paths'] = [current_source, None]
                                                destination = _output_path(source, output_mode, directory)
                                                dest = os.fspath(destination)
                                                current_dest = os.path.realpath(dest)
                                                if previous and previous[1]:
                                                    if os.path.normcase(current_dest) != os.path.normcase(previous[1]):
                                                        raise ValueError(trans.t('converter_retry_path_changed'))
                                                    dest = current_dest
                                                records[index]['recovery_paths'][1] = current_dest
                                                _check_output_directory(destination)
                                                if not os.path.isfile(source):
                                                    raise FileNotFoundError(errno.ENOENT, os.strerror(errno.ENOENT), source)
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
                                            rec = records[index]
                                            rec['status'] = 'failed'
                                            rec['errors'].append(_error_text(exc))
                                            finish(rec)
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
                                        rec = records[index]
                                        rec['status'] = 'failed'
                                        rec['errors'].append(_error_text(exc))
                                        finish(rec)
                                        pending = None
                                        continue
                                    if ram > free_ram or disk > free_disk:
                                        if active:
                                            break
                                        reason = ((trans.t('converter_memory_error') if snapshot.ram_known
                                                   else trans.t('converter_memory_unknown'))
                                                  if ram > free_ram else trans.t('converter_space_error'))
                                        rec = records[index]
                                        rec['status'] = 'failed'
                                        rec['errors'].append(reason)
                                        finish(rec)
                                        pending = None
                                        continue
                                    if stopped():
                                        break
                                    future = pool.submit(_convert_source, index, source, dest, ext,
                                                         count, stopped, item, **options)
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
                        heif_options.DECODE_THREADS = previous_heif_threads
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
        counts = {status: sum(rec['status'] == status for rec in records)
                  for status in ('success', 'failed', 'partial', 'cancelled', 'not_started')}
        if skip_same_format:
            counts['skipped'] = sum(rec['status'] == 'skipped' for rec in records)
        return dict(items=records, counts=counts, user_cancelled=bool(cancelled()),
                    scheduler_error=scheduler_error)


def _raw_preview_pages(tif, should_cancel=None):
    """Visit bounded TIFF preview/pyramid headers without touching pixel data."""
    pending = [(iter(tif.pages), 0)]
    seen = set()
    visited = 0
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
        offset = page.offset
        if offset in seen:
            continue
        seen.add(offset)
        yield page
        if depth < 8 and page.pages:
            pending.append((iter(page.pages), depth + 1))


def _tiff_tag_integers(tag):
    """Normalize a TIFF offset/length tag to non-negative integers.

    JPEG interchange tags are vectors per the TIFF specification: tifffile
    returns a tuple even for the single-value tags common in NEF previews,
    while other readers may return a scalar. Accept both shapes. A value that
    is empty, negative, or not a true integer is malformed and must not be
    turned into a plausible-looking container offset.
    """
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
    if any(integer < 0 for integer in integers):
        return None
    return integers


def _embedded_raw_jpegs(path, should_cancel=None):
    """Yield bounded JPEG ranges in display order, one encoded image at a time."""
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

    if Path(path).suffix.lower() == '.raf':
        with open(path, 'rb') as stream:
            header = stream.read(92)
        if len(header) == 92 and header.startswith(b'FUJIFILMCCD-RAW'):
            encoded = payload(*struct.unpack('>II', header[84:92]))
            if encoded is not None:
                yield encoded
            return
    # ORF (TIFF layout, non-TIFF magic) and CR3 (ISO boxes) are not TIFF
    # files to tifffile; their previews are located by bounded header reads.
    from core import raw_container_previews as containers
    try:
        with open(path, 'rb') as stream:
            signature = stream.read(12)
            size = os.fstat(stream.fileno()).st_size
            if signature[:4] in containers.ORF_MAGIC:
                ranges = containers.orf_jpeg_ranges(stream, size, should_cancel)
            elif signature[4:12] == b'ftypcrx ':
                ranges = containers.cr3_jpeg_ranges(stream, size, should_cancel)
            else:
                ranges = None
    except InterruptedError:
        raise
    except OSError:
        return
    if ranges is not None:
        try:
            for offset, length in ranges:
                encoded = payload(offset, length)
                if encoded is not None:
                    yield encoded
                    encoded = None
        except InterruptedError:
            raise
        except OSError:
            pass
        return
    try:
        with tifffile.TiffFile(path) as tif:
            candidates = list(_raw_preview_pages(tif, should_cancel))
            # Prefer a preview large enough for the workspace, then the largest
            # smaller thumbnail. Do not select a tiny IFD ahead of a real preview.
            candidates.sort(key=lambda p: (max(p.imagewidth, p.imagelength) < 768,
                                          p.imagewidth * p.imagelength if max(p.imagewidth, p.imagelength) >= 768
                                          else -p.imagewidth * p.imagelength))
            seen = set()
            for page in candidates:
                ranges = []
                offsets = _tiff_tag_integers(page.tags.get(513))
                lengths = _tiff_tag_integers(page.tags.get(514))
                # Parallel vectors describe one pair per index. A mismatched
                # count is ambiguous: never truncate to the short vector or
                # broadcast one value across several ranges.
                if offsets is not None and lengths is not None and len(offsets) == len(lengths):
                    ranges.extend(zip(offsets, lengths))
                if (page.photometric.name in ('RGB', 'YCBCR')
                        and page.compression.value in (6, 7) and len(page.dataoffsets) == 1):
                    ranges.append((page.dataoffsets[0], page.databytecounts[0]))
                for offset, length in ranges:
                    if (offset, length) in seen:
                        continue
                    seen.add((offset, length))
                    encoded = payload(offset, length)
                    if encoded is not None:
                        yield encoded
                        encoded = None
    except InterruptedError:
        raise
    except (OSError, ValueError, tifffile.TiffFileError):
        return


def thumbnail_rgb(path, size=(96, 72)):
    """Use embedded RAW previews and JPEG decoder scaling; skip giant rasters.

    A missing/unsupported preview is an honest placeholder in the dialog, not
    an excuse to unpack a full camera sensor or a large TIFF/PNG page.
    """
    def render(image, orientation=None):
        if orientation is None:
            orientation = int(read_image_exif(image).get(274, 1))
        original_width, original_height = image.width, image.height
        scratch = 0
        if image.format == 'JPEG':
            components = len(image.getbands())
            progressive = bool(image.info.get('progressive') or image.info.get('progression'))
            # draft scales output pixels, but progressive libjpeg still retains
            # every original 8x8 block's signed 16-bit DCT coefficients.
            if progressive:
                blocks = ((original_width + 7) // 8) * ((original_height + 7) // 8)
                scratch = blocks * 64 * components * 2
            scratch += ((original_width + 15) // 16) * 16 * components * 64 + 1024 * 1024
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
        from core.source_frames import _raw_preview, _UnavailablePreview
        with image_loader.rawpy.RawPy() as raw:
            raw.open_file(os.fspath(path))
            flip = raw.sizes.flip
            orientation = (1, 2, 4, 3, 5, 8, 6, 7)[flip] if flip in range(8) else 1
            pixels = _raw_preview(raw, orientation, path)
        if isinstance(pixels, _UnavailablePreview):
            raise ValueError('No bounded embedded RAW preview is available')
        pixels = to_display_uint8(pixels)
        return render(Image.fromarray(cv2.cvtColor(pixels, cv2.COLOR_BGR2RGB)), orientation=1)
    if Path(path).suffix.lower() in ('.tif', '.tiff'):
        with tifffile.TiffFile(path) as tif:
            from core.source_frames import _matching_tiff_previews, _tiff_orientation
            pages = iter(tif.pages)
            first = next((page for page in pages if not page.is_reduced), None)
            if first is None:
                raise ValueError('No full-resolution TIFF page is available')
            following = takewhile(lambda page: page.is_reduced, pages)
            candidates = chain((first,), _matching_tiff_previews(first, following, should_cancel=None))
            small = [p for p in candidates if p.imagewidth * p.imagelength <= 4_000_000
                     and p.photometric.name in ('RGB', 'MINISBLACK')]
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
