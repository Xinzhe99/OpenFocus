"""Bounded PNG, JPEG, and Pillow preview decoding and transparency inspection."""
from io import BytesIO
import os
import struct
import zlib

import cv2
import numpy as np
from PIL import Image

from utils.logging_setup import get_logger

logger = get_logger(__name__)


def _scale_resize_op(operation):
    from core import source_frames as _sf
    if operation['operation'] != 'resize':
        return operation
    w, h = _sf._scaled_size(operation['width'], operation['height'])
    return dict(operation, width=w, height=h)


def _apply_preview_transforms(preview, transforms):
    from core import source_frames as _sf
    for operation in transforms:
        preview = _sf._small(_sf._operation(preview, _scale_resize_op(operation)))
    return preview


def _read_stream_at(stream, offset, size):
    position = stream.tell()
    try:
        stream.seek(offset)
        return stream.read(size)
    finally:
        stream.seek(position)


def _read_png_ihdr(stream):
    header = _read_stream_at(stream, 0, 33)
    if len(header) != 33 or header[:16] != b'\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR':
        return None
    w, h, bits, color_type = struct.unpack('>IIBB', header[16:26])
    return header, w, h, bits, color_type


def _jpeg_header_is_single_scan(image, components):
    stream = getattr(image, 'fp', None)
    if stream is None or not components or image.info.get('progressive') or image.info.get('progression'):
        return False
    position = stream.tell()
    try:
        stream.seek(0)
        if stream.read(2) != b'\xff\xd8':
            return False
        sequential = False
        while stream.tell() < position:
            marker = stream.read(2)
            while marker == b'\xff\xff':
                marker = b'\xff' + stream.read(1)
            if len(marker) != 2 or marker[0] != 0xff:
                return False
            code, length = marker[1], int.from_bytes(stream.read(2), 'big')
            if length < 2 or stream.tell() + length - 2 > position:
                return False
            if code == 0xda:
                return sequential and length == 6 + 2 * components and stream.read(1) == bytes((components,))
            if code in (0xc0, 0xc1) and not sequential:
                sequential = True
            elif code not in (0xc4, 0xdb, 0xdd, 0xfe) and not 0xe0 <= code <= 0xef:
                return False
            stream.seek(length - 2, os.SEEK_CUR)
        return False
    finally:
        stream.seek(position)


def _jpeg_full_buffer_bytes(width, height, components):
    return 2 * components * (width + 31) * (height + 31)


def _decode_spng_stream(image, should_cancel, *, allow_color_types=(0, 2, 6), extra_bytes=0):
    from core import source_frames as _sf
    from core.resource_policy import require_memory
    if (stream := image.fp) is None:
        return None
    position = stream.tell()
    try:
        parsed = _read_png_ihdr(stream)
        if parsed is None or parsed[3] != 8 or parsed[4] not in allow_color_types or position < 41 or parsed[1:3] != image.size:
            return None
        header, width, height, _, color_type = parsed
        channels = {0: 1, 2: 3, 4: 2, 6: 4}[color_type]
        raster_bytes = width * height * channels
        if raster_bytes > _sf.PREVIEW_DECODE_BUDGET:
            return None
        stream.seek(position - 4)
        if stream.read(4) != b'IDAT':
            return None
        start, data_bytes = position - 8, os.fstat(stream.fileno()).st_size - (position - 8)
        encoded_bytes = len(header) + data_bytes
        working = max(encoded_bytes + raster_bytes + 3 * width * channels + 128 * 1024, extra_bytes)
        if data_bytes < 12 or working > _sf._PREVIEW_WORKING_BYTES:
            return None
        require_memory(working)
        _sf._check_preview_cancel(should_cancel)
        stream.seek(start)
        encoded = bytearray(encoded_bytes)
        encoded[:len(header)] = header
        with memoryview(encoded) as output:
            if stream.readinto(output[len(header):]) != data_bytes:
                raise OSError('Truncated PNG pixel stream')
    finally:
        stream.seek(position)
    _sf._check_preview_cancel(should_cancel)
    try:
        import imagecodecs
        decoded = imagecodecs.spng_decode(encoded)
    except (ImportError, RuntimeError, ValueError):
        return None
    del encoded
    _sf._check_preview_cancel(should_cancel)
    expected_shape = (height, width) if channels == 1 else (height, width, channels)
    return (decoded, channels) if (decoded is not None and decoded.dtype == np.uint8 and decoded.shape == expected_shape) else None


def _png_preview_extra_bytes(image, target, channels, alpha, orientation):
    (width, height), (tw, th) = image.size, target
    raster_bytes, reduced_bytes, display_bytes = width * height * channels, tw * th * channels, tw * th * (4 if alpha else 3)
    resize_bytes = 0
    if target != image.size:
        scratch = (4 * ((width // tw) * (height // th) + tw * channels) if width % tw == height % th == 0
                   else 24 * (width + height) + 4 * (th + 1) + 8 * tw * channels * min(th, max(1, cv2.getNumThreads())))
        resize_bytes = raster_bytes + reduced_bytes + scratch
    return max(resize_bytes, reduced_bytes + display_bytes, 2 * display_bytes if 2 <= orientation <= 8 else 0)


def _format_png_preview(decoded, channels, target, image_size, alpha, should_cancel):
    from core import source_frames as _sf
    if target != image_size:
        decoded = cv2.resize(decoded, target, interpolation=cv2.INTER_AREA)
        _sf._check_preview_cancel(should_cancel)
    if channels == 2:
        if alpha:
            out = np.empty((decoded.shape[0], decoded.shape[1], 4), dtype=np.uint8)
            out[:, :, :3], out[:, :, 3] = decoded[:, :, :1], decoded[:, :, 1]
            return out
        return cv2.cvtColor(decoded[:, :, 0], cv2.COLOR_GRAY2BGR)
    conv = ({1: cv2.COLOR_GRAY2BGRA, 3: cv2.COLOR_RGB2BGRA, 4: cv2.COLOR_RGBA2BGRA} if alpha
            else {1: cv2.COLOR_GRAY2BGR, 3: cv2.COLOR_RGB2BGR, 4: cv2.COLOR_RGBA2BGR})
    return cv2.cvtColor(decoded, conv[channels])


def _png_preview(image, target, alpha, orientation, should_cancel):
    if image.fp is None or (parsed := _read_png_ihdr(image.fp)) is None or parsed[3] != 8 or parsed[4] not in (0, 2, 6):
        return None
    extra = _png_preview_extra_bytes(image, target, {0: 1, 2: 3, 6: 4}[parsed[4]], alpha, orientation)
    result = _decode_spng_stream(image, should_cancel, allow_color_types=(0, 2, 6), extra_bytes=extra)
    return None if result is None else _format_png_preview(result[0], result[1], target, image.size, alpha, should_cancel)


def _png_scanline_is_opaque(buf, offset, row_bytes, row_idx, bpp, alpha_offsets):
    try:
        from core._native import load_native
        native = load_native()
        fn = getattr(native, "of_io_png_scanline_opaque", None) if native is not None else None
        if (fn is not None and alpha_offsets and bpp > 0 and offset + row_bytes <= len(buf)):
            verdict = int(fn(np.frombuffer(buf, dtype=np.uint8), offset, row_bytes, row_idx,
                             bpp, len(alpha_offsets)))
            return None if verdict < 0 else bool(verdict)
    except (ImportError, OSError, RuntimeError, AttributeError, TypeError, ValueError):
        pass
    flt = buf[offset]
    if flt > 4:
        return None
    pixels = np.frombuffer(buf, dtype=np.uint8, count=row_bytes - 1, offset=offset + 1)
    try:
        for off in alpha_offsets:
            lane = pixels[off::bpp]
            if flt == 0 or (row_idx == 0 and flt == 2):
                ok = np.all(lane == 255)
            elif flt == 1 or (row_idx == 0 and flt == 4):
                ok = lane[0] == 255 and np.all(lane[1:] == 0)
            elif row_idx == 0:
                ok = lane[0] == 255 and np.all(lane[1:] == 128)
            elif flt in (2, 4):
                ok = np.all(lane == 0)
            else:
                ok = lane[0] == 128 and np.all(lane[1:] == 0)
            if not ok:
                return False
        return True
    finally:
        del pixels


def _png_stream_has_transparency(path, expected_size, expected_dtype, should_cancel=None):
    """Stream non-interlaced 8/16-bit LA/RGBA PNG IDAT rows in O(width) memory."""
    from core import source_frames as _sf
    from core.resource_policy import ResourceLimitError, require_memory
    expected_w, expected_h = expected_size
    dtype = np.dtype(expected_dtype)
    if expected_w <= 0 or expected_h <= 0 or dtype not in (np.dtype(np.uint8), np.dtype(np.uint16)):
        return None
    expected_depth = 8 if dtype == np.dtype(np.uint8) else 16
    row_bytes = height = bpp = offset = row_idx = 0
    alpha_offsets, decomp, buf = (), None, bytearray()
    saw_ihdr = saw_idat = saw_iend = False

    def _feed_zlib(data, *, flush=False):
        nonlocal offset, row_idx
        out = decomp.flush(262144) if flush else decomp.decompress(data, 262144)
        while out:
            buf.extend(out)
            while offset + row_bytes <= len(buf):
                if row_idx >= height or (opaque := _png_scanline_is_opaque(buf, offset, row_bytes, row_idx, bpp, alpha_offsets)) is None:
                    return False
                if not opaque:
                    return True
                row_idx, offset = row_idx + 1, offset + row_bytes
                if row_idx & 63 == 0:
                    _sf._check_preview_cancel(should_cancel)
            if offset:
                del buf[:offset]
                offset = 0
            if not flush and not decomp.unconsumed_tail:
                break
            _sf._check_preview_cancel(should_cancel)
            out = decomp.flush(262144) if flush else decomp.decompress(decomp.unconsumed_tail, 262144)
        return None

    try:
        with open(path, 'rb') as fh:
            if fh.read(8) != b'\x89PNG\r\n\x1a\n':
                return None
            while len(chunk_hdr := fh.read(8)) == 8:
                length, ctype = int.from_bytes(chunk_hdr[:4], 'big'), chunk_hdr[4:8]
                if not saw_ihdr:
                    if ctype != b'IHDR' or length != 13 or len(ihdr := fh.read(13)) != 13 or len(fh.read(4)) != 4:
                        return None
                    w, height, bit_depth, color_type, comp, flt_m, interlace = struct.unpack('>IIBBBBB', ihdr)
                    if (w, height) != (expected_w, expected_h) or bit_depth != expected_depth or color_type not in (4, 6) or comp or flt_m or interlace:
                        return None
                    sample_bytes = bit_depth // 8
                    bpp = (2 if color_type == 4 else 4) * sample_bytes
                    row_bytes, alpha_offsets = 1 + w * bpp, tuple(bpp - sample_bytes + i for i in range(sample_bytes))
                    require_memory(row_bytes * 4 + 512 * 1024)
                    decomp, saw_ihdr = zlib.decompressobj(), True
                elif ctype in (b'acTL', b'tRNS'):
                    return None
                elif ctype == b'IDAT':
                    saw_idat, remaining = True, length
                    while remaining > 0:
                        _sf._check_preview_cancel(should_cancel)
                        if not (piece := fh.read(min(65536, remaining))):
                            return None
                        remaining -= len(piece)
                        if (verdict := _feed_zlib(piece)) is not None:
                            return True if verdict else None
                    if len(fh.read(4)) != 4:
                        return None
                elif ctype == b'IEND':
                    if length != 0 or len(fh.read(4)) != 4:
                        return None
                    saw_iend = True
                    break
                else:
                    fh.seek(length + 4, os.SEEK_CUR)
            else:
                return None
        if not (saw_ihdr and saw_idat and saw_iend):
            return None
        if (verdict := _feed_zlib(b'', flush=True)) is not None:
            return True if verdict else None
        return False if (row_idx == height and len(buf) == offset and decomp.eof) else None
    except InterruptedError:
        raise
    except (ImportError, OSError, zlib.error, ValueError, ResourceLimitError):
        return None


def _decode_png16_via_imagecodecs(path, working, should_cancel):
    from core import source_frames as _sf
    from core.resource_policy import require_memory
    require_memory(working)
    _sf._check_preview_cancel(should_cancel)
    import imagecodecs
    with open(path, 'rb') as fh:
        raw_bytes = fh.read()
    _sf._check_preview_cancel(should_cancel)
    decoded = imagecodecs.png_decode(raw_bytes)
    del raw_bytes
    _sf._check_preview_cancel(should_cancel)
    return decoded


def _read_png_keyed_gray(image, source_path, info, itemsize):
    key = info['transparency']
    if image.mode == 'L':
        if image.fp is not None:
            bits = int.from_bytes(_read_stream_at(image.fp, 24, 1), 'big')
        elif source_path:
            with open(source_path, 'rb') as fh:
                bits = int.from_bytes(_read_stream_at(fh, 24, 1), 'big')
        else:
            bits = None
        if bits in (2, 4):
            key *= 255 // ((1 << bits) - 1)
    gray = np.asarray(image, dtype=np.uint16 if itemsize == 2 else np.uint8)
    return (gray * 255 if image.mode == '1' else gray), key


def _inspect_pil_alpha(path, image, dtype, *, target=None, orientation=1, should_cancel=None):
    from core import source_frames as _sf
    from core.resource_policy import ResourceLimitError, require_memory
    _sf._check_preview_cancel(should_cancel)
    info, (width, height) = getattr(image, 'info', {}), image.size
    image_format = getattr(image, 'format', None)
    is_png = image_format == 'PNG'
    is_bmp = image_format == 'BMP'
    is_apng = getattr(image, 'custom_mimetype', None) == 'image/apng'
    try:
        if is_png and 'transparency' not in info and not is_apng:
            if dtype == np.uint8 and target is not None and image.fp is not None:
                extra = _png_preview_extra_bytes(image, target, len(image.getbands()), True, orientation)
                if (spng := _decode_spng_stream(image, should_cancel, allow_color_types=(4, 6), extra_bytes=extra)) is not None:
                    decoded, ch = spng
                    transparent = bool(decoded.size > 0 and np.min(decoded[..., -1]) != 255)
                    return transparent, _format_png_preview(decoded, ch, target, image.size, transparent, should_cancel)
            if (streamed := _png_stream_has_transparency(path, image.size, dtype, should_cancel=should_cancel)) is not None:
                return streamed, None
            if dtype == np.uint16:
                raster_bytes = width * height * len(image.getbands()) * 2
                working = os.path.getsize(path) + raster_bytes + 128 * 1024
                if raster_bytes <= _sf.PREVIEW_DECODE_BUDGET and working <= _sf._PREVIEW_WORKING_BYTES:
                    decoded = _decode_png16_via_imagecodecs(path, working, should_cancel)
                    if decoded is not None and decoded.ndim == 3 and decoded.shape[2] in (2, 4):
                        return bool(decoded.size > 0 and np.min(decoded[..., -1]) != np.iinfo(decoded.dtype).max), None
        working = width * height * max(4, len(image.getbands())) * dtype.itemsize * 4
        if working > _sf.PREVIEW_DECODE_BUDGET:
            return True, None
        require_memory(working)
        _sf._check_preview_cancel(should_cancel)
        if is_png and type(info.get('transparency')) is int and image.mode in ('1', 'L', 'I', 'I;16', 'I;16B'):
            gray, key = _read_png_keyed_gray(image, path, info, dtype.itemsize)
            return bool(np.any(gray == key)), None
        if is_png and isinstance(info.get('transparency'), tuple) and image.mode == 'RGB':
            key = tuple(int(v) for v in info['transparency'][:3])
            if dtype == np.uint16:
                encoded_bytes = os.path.getsize(path)
                if working + encoded_bytes > _sf._PREVIEW_WORKING_BYTES:
                    return True, None
                arr = _decode_png16_via_imagecodecs(path, working + encoded_bytes, should_cancel)
                if arr is None or arr.ndim != 3 or arr.shape[2] not in (3, 4):
                    return True, None
                if arr.shape[2] == 4:
                    return bool(arr.size > 0 and np.min(arr[..., 3]) != np.iinfo(arr.dtype).max), None
            elif any(v < 0 or v > 255 for v in key):
                return False, None
            else:
                arr = np.asarray(image)
            return bool(np.any((arr[..., 0] == key[0]) & (arr[..., 1] == key[1]) & (arr[..., 2] == key[2]))), None
        if is_bmp and image.mode in ('RGBA', 'RGBa'):
            pixels = np.asarray(image)
            if (pixels.ndim == 3 and pixels.shape[2] == 4 and pixels.dtype in (np.uint8, np.uint16)
                    and pixels.size > 0 and int(np.max(pixels[..., 3])) == 0 and int(np.max(pixels[..., :3])) > 0):
                return False, None
        alpha_band = (image if image.mode in ('RGBA', 'LA', 'RGBa', 'La') else image.convert('RGBA')).getchannel('A')
        return bool(alpha_band.getextrema()[0] < 255), None
    except InterruptedError:
        raise
    except (ImportError, OSError, RuntimeError, ValueError, ResourceLimitError):
        return True, None


def _check_preview_budget(working, width, height, orientation=1, kind='Preview decoder', *, budget=None):
    from core import source_frames as _sf
    if budget is None:
        budget = _sf.PREVIEW_DECODE_BUDGET
    if working > budget:
        logger.warning('%s exceeds budget size=%sx%s need=%d budget=%d', kind, width, height, working, budget)
        return _sf._orient(_sf._unavailable_preview(width, height), orientation)
    return None


def _pil_preview(image, *, itemsize=1, alpha=False, jpeg_single_scan=None, orientation=1, should_cancel=None):
    from core import source_frames as _sf
    width, height = image.size
    target = _sf._scaled_size(width, height)
    components, info, cmyk = len(image.getbands()), getattr(image, 'info', {}), image.mode == 'CMYK'
    profile, source_path = info.get('icc_profile', b''), getattr(image, 'filename', '')
    jpeg = getattr(image, 'format', None) == 'JPEG'
    if jpeg and jpeg_single_scan is None:
        jpeg_single_scan = _jpeg_header_is_single_scan(image, components)
    coefficients = (_jpeg_full_buffer_bytes(width, height, components)
                    if info.get('progressive') or info.get('progression') or (jpeg and not jpeg_single_scan) else 0)
    # Multi-scan JPEGs retain coefficients at original size even when decoding a reduced raster.
    budget = _sf._JPEG_PREVIEW_WORKING_BYTES if jpeg and source_path and not cmyk and coefficients else _sf.PREVIEW_DECODE_BUDGET
    row_scratch = width * max(4, max(3, components)) * 32
    from core.resource_policy import ResourceLimitError, require_memory
    default_thumb = Image.Image.thumbnail is _sf._DEFAULT_PIL_THUMBNAIL
    if (getattr(image, 'format', None) == 'PNG' and source_path and itemsize == 1
            and 'transparency' not in info and getattr(image, 'custom_mimetype', None) != 'image/apng' and default_thumb):
        if (preview := _png_preview(image, target, alpha, orientation, should_cancel)) is not None:
            return preview
    if jpeg and source_path and not cmyk and not alpha and itemsize == 1 and default_thumb and os.path.isfile(source_path):
        scale_den = next((k for k in (8, 4, 2) if (width + k - 1) // k >= target[0] and (height + k - 1) // k >= target[1]), 1)
        if scale_den > 1:
            working = ((width + scale_den - 1) // scale_den) * ((height + scale_den - 1) // scale_den) * max(4, components) * 4 + coefficients + row_scratch
            if (unavailable := _check_preview_budget(working, width, height, budget=budget)) is not None:
                return unavailable
            try:
                import imagecodecs
                with open(source_path, 'rb') as fh:
                    encoded_bytes = os.fstat(fh.fileno()).st_size
                    raw_bytes = None
                    if working + encoded_bytes <= max(budget, _sf._PREVIEW_WORKING_BYTES):
                        require_memory(working + encoded_bytes)
                        _sf._check_preview_cancel(should_cancel)
                        raw_bytes = fh.read(encoded_bytes)
                if raw_bytes is not None:
                    _sf._check_preview_cancel(should_cancel)
                    try:
                        decoded = imagecodecs.jpeg8_decode(raw_bytes, outcolorspace='BGR', scale=(1, scale_den))
                    except TypeError:
                        decoded = None
                    del raw_bytes
                    if decoded is not None:
                        _sf._check_preview_cancel(should_cancel)
                        return decoded if decoded.shape[:2][::-1] == target else cv2.resize(decoded, target, interpolation=cv2.INTER_AREA)
            except InterruptedError:
                raise
            except (ImportError, OSError, RuntimeError, ValueError, ResourceLimitError):
                pass
    image.draft('CMYK' if cmyk else 'RGB', target)
    working = image.width * image.height * max(4, len(image.getbands())) * itemsize * 4 + coefficients + row_scratch
    if (unavailable := _check_preview_budget(working, width, height, budget=budget)) is not None:
        return unavailable
    require_memory(working)
    _sf._check_preview_cancel(should_cancel)
    if (getattr(image, 'format', None) == 'PNG' and alpha and type(info.get('transparency')) is int
            and image.mode in ('1', 'L', 'I', 'I;16', 'I;16B')):
        gray, key = _read_png_keyed_gray(image, source_path, info, itemsize)
        display = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGRA)
        display[..., 3][gray == key] = 0
        _sf._check_preview_cancel(should_cancel)
        return _sf._small(display)
    image.thumbnail((_sf.PREVIEW_EDGE, _sf.PREVIEW_EDGE), Image.Resampling.LANCZOS)
    _sf._check_preview_cancel(should_cancel)
    if cmyk:
        from core.image_loader import cmyk_to_bgr
        return cmyk_to_bgr(image, source_path, profile)
    if image.mode in ('I', 'I;16', 'I;16B'):
        return cv2.cvtColor(np.asarray(image).astype(np.uint16), cv2.COLOR_GRAY2BGR)
    return cv2.cvtColor(np.asarray(image.convert('RGBA' if alpha else 'RGB')), cv2.COLOR_RGBA2BGRA if alpha else cv2.COLOR_RGB2BGR)


def _normalize_preview_bgr(image, context_label, *, allow_zero_padding=False):
    from core import source_frames as _sf
    from core.image_loader import UnsupportedTransparency, _has_transparency, _normalize_bgr
    allow_zero_padding = allow_zero_padding or 'BMP' in context_label.upper()
    if _has_transparency(image, allow_zero_padding=allow_zero_padding):
        raise UnsupportedTransparency(f'Transparent {context_label} are unsupported')
    return _sf._small(_normalize_bgr(image))


def _sort_preview_pages(pages):
    from core import source_frames as _sf
    edge = _sf.PREVIEW_EDGE
    pages.sort(key=lambda p: (
        max(p.imagewidth, p.imagelength) < edge,
        p.imagewidth * p.imagelength if max(p.imagewidth, p.imagelength) >= edge else -p.imagewidth * p.imagelength,
    ))


def _reorient_page_preview(preview, page, orientation):
    from core import source_frames as _sf
    po = _sf._tiff_orientation(page)
    return _sf._orient(_sf._orient(preview, {6: 8, 8: 6}.get(po, po)), orientation)


def _decode_pil_preview_bytes(encoded, orientation, should_cancel):
    from core import source_frames as _sf
    try:
        with Image.open(BytesIO(encoded)) as image:
            preview = _sf._pil_preview(image, should_cancel=should_cancel)
        if not isinstance(preview, _sf._UnavailablePreview):
            _sf._check_preview_cancel(should_cancel)
            return _sf._orient(preview, orientation)
    except InterruptedError:
        raise
    except (OSError, ValueError, MemoryError, Image.DecompressionBombError):
        pass
    finally:
        del encoded
    return None


def _scan_pil_source(path, stamp, scale, extension, header_only, should_cancel, metadata_out, profiles_out):
    from core import source_frames as _sf
    with Image.open(path) as image:
        from core.image_loader import _JPEG_EXTENSIONS, _pil_image_profile, _pil_metadata_from_image, _pil_source_dtype, validate_pil_header
        validate_pil_header(path, image)
        (raw_w, raw_h), bands = image.size, image.getbands()
        alpha, dtype, parsed_exif = ('A' in bands or 'transparency' in image.info), _pil_source_dtype(image), _sf.read_image_exif(image)
        orientation = int(parsed_exif.get(274, 1))
        width, height = _sf._orient_dims(raw_w, raw_h, orientation)
        if metadata_out is not None:
            exif, profile = _pil_metadata_from_image(path, image, pre_exif=parsed_exif)
            _sf._record_scan_metadata(metadata_out, profiles_out, exif, profile)
        elif profiles_out is not None:
            profiles_out.append(_pil_image_profile(path, image))
        preview = None
        if alpha:
            target = None if header_only else _sf._scaled_size(raw_w, raw_h)
            alpha, preview = _inspect_pil_alpha(path, image, dtype, target=target, orientation=orientation, should_cancel=should_cancel)
            if preview is not None:
                preview = _sf._orient(preview, orientation)
        grayscale = image.mode in ('1', 'L', 'I', 'I;16', 'I;16B') and not alpha
        jpeg_components = len(bands) if image.format == 'JPEG' and image.mode in ('L', 'RGB') and not alpha and extension in _JPEG_EXTENSIONS else 0
        jpeg_single_scan = _jpeg_header_is_single_scan(image, jpeg_components) if jpeg_components else None
        if not header_only and preview is None:
            preview = _sf._orient(_sf._pil_preview(image, itemsize=dtype.itemsize, alpha=alpha, jpeg_single_scan=jpeg_single_scan,
                                                   orientation=orientation, should_cancel=should_cancel), orientation)
    _sf._check_preview_cancel(should_cancel)
    return _sf._make_source_frame(path, 0, height, width, 4 if alpha else 3, dtype, preview, stamp, scale, orientation,
                                  grayscale=grayscale, _jpeg_components=jpeg_components, _jpeg_single_scan=bool(jpeg_single_scan))
