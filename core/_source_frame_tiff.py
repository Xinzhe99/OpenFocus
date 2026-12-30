"""Bounded TIFF preview decoding, alpha validation, and multipage TIFF scanning."""
import math

import cv2
import numpy as np

from utils.logging_setup import get_logger

logger = get_logger(__name__)


def _tiff_orientation(page):
    tag = getattr(page, 'tags', {}).get('Orientation')
    return int(tag.value) if tag is not None else 1


def _tiff_tag_int(page, code, name=None):
    tags = getattr(page, 'tags', None)
    if tags is None:
        return None
    tag = None
    try:
        tag = tags.get(code)
    except (AttributeError, KeyError, TypeError, ValueError):
        tag = None
    if tag is None and name is not None:
        try:
            tag = tags.get(name)
        except (AttributeError, KeyError, TypeError, ValueError):
            tag = None
    if tag is None:
        return None
    value = getattr(tag, 'value', tag)
    if isinstance(value, (tuple, list)):
        value = value[0] if value else None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def is_tiff_auxiliary_page(page, primary_page=None, *, page_index=0) -> bool:
    """Whether a TIFF page is a thumbnail, mask, or reduced overview rather than a source frame."""
    if getattr(page, 'is_reduced', False) or getattr(page, 'is_mask', False):
        return True
    if _tiff_tag_int(page, 255, 'SubfileType') == 2:
        return True
    if primary_page is None or page_index <= 0:
        return False
    try:
        cw = int(getattr(page, 'imagewidth', 0) or 0)
        ch = int(getattr(page, 'imagelength', 0) or 0)
        pw = int(getattr(primary_page, 'imagewidth', 0) or 0)
        ph = int(getattr(primary_page, 'imagelength', 0) or 0)
    except (TypeError, ValueError):
        return False
    if not (0 < cw < pw and 0 < ch < ph):
        return False
    try:
        compression = int(getattr(page, 'compression', 0) or 0)
    except (TypeError, ValueError):
        compression = 0
    if compression == 6:
        return True
    if max(cw, ch) <= 512 and cw * 4 <= pw and ch * 4 <= ph:
        return True
    if (cw * 2 <= pw and ch * 2 <= ph
            and abs(cw * ph - ch * pw) <= max(pw, ph) * 2):
        return True
    return False


def iter_tiff_source_pages(pages):
    """Yield ``(index, page)`` for source frames, skipping auxiliary TIFF pages."""
    primary = None
    for index, page in enumerate(pages):
        if is_tiff_auxiliary_page(page, primary, page_index=index):
            continue
        if primary is None:
            primary = page
        yield index, page


_OPENCV_TIFF_ORIENTS = None


def _opencv_tiff_orients() -> bool:
    """Whether this OpenCV build applies TIFF orientation even with the ignore flag."""
    global _OPENCV_TIFF_ORIENTS
    if _OPENCV_TIFF_ORIENTS is not None:
        return _OPENCV_TIFF_ORIENTS
    if getattr(cv2, '__version__', None) is None:
        return False
    try:
        import io
        import tifffile
        raw = np.arange(12, dtype=np.uint8).reshape(1, 4, 3)
        buffer = io.BytesIO()
        with tifffile.TiffWriter(buffer) as writer:
            writer.write(raw, photometric='rgb', extratags=[(274, 'H', 1, 2, False)])
        ok, pages = cv2.imdecodemulti(
            np.frombuffer(buffer.getvalue(), dtype=np.uint8),
            flags=cv2.IMREAD_UNCHANGED | getattr(cv2, 'IMREAD_IGNORE_ORIENTATION', 128),
            range=(0, 1))
        _OPENCV_TIFF_ORIENTS = bool(
            ok and len(pages) == 1 and pages[0].shape[:2] == (1, 4)
            and int(pages[0][0, 0, 2]) == int(raw[0, 3, 0]))
    except Exception:
        _OPENCV_TIFF_ORIENTS = False
    return _OPENCV_TIFF_ORIENTS


def _opencv_tiff_orientation_applied(page, image) -> bool:
    """Whether OpenCV already returned EXIF-oriented TIFF pixels."""
    if _tiff_orientation(page) in (5, 6, 7, 8) and page.imagewidth != page.imagelength:
        return tuple(image.shape[:2]) == (page.imagewidth, page.imagelength)
    return _opencv_tiff_orients()


def _orient_opencv_tiff(page, image):
    orientation = _tiff_orientation(page)
    if orientation == 1 or orientation not in (2, 3, 4, 5, 6, 7, 8) or _opencv_tiff_orientation_applied(page, image):
        return image
    from core.image_loader import _orient_tiff_pixels
    return _orient_tiff_pixels(page, image)


def _opencv_tiff_preview_bytes(page) -> int:
    from core import source_frames as _sf
    working = page.imagewidth * page.imagelength * max(3, page.samplesperpixel) * np.dtype(page.dtype).itemsize * 4
    if working <= _sf.PREVIEW_DECODE_BUDGET and (size := getattr(getattr(getattr(page, 'parent', None), 'filehandle', None), 'size', None)) is not None:
        working += int(size) * 2
    return working


def _opencv_tiff_preview(page):
    from core import source_frames as _sf
    if (unavailable := _sf._check_preview_budget(_opencv_tiff_preview_bytes(page), page.imagewidth, page.imagelength,
                                                 _tiff_orientation(page), 'TIFF native preview')) is not None:
        return unavailable
    from core.resource_policy import require_memory
    require_memory(_opencv_tiff_preview_bytes(page))
    ok, pages = cv2.imdecodemulti(
        np.memmap(page.parent.filehandle.path, dtype=np.uint8, mode='r'),
        flags=cv2.IMREAD_UNCHANGED | getattr(cv2, 'IMREAD_IGNORE_ORIENTATION', 128),
        range=(page.index, page.index + 1))
    if not ok or len(pages) != 1:
        raise ValueError(f'Could not decode TIFF preview page {page.index + 1}')
    return _orient_opencv_tiff(page, _sf._normalize_preview_bgr(pages[0], 'TIFF pages'))


def _prefer_eager_opencv_lzw(page) -> bool:
    from core import source_frames as _sf
    return _opencv_tiff_preview_bytes(page) <= _sf.PREVIEW_DECODE_BUDGET or not (hasattr(page, 'segments') and hasattr(page, 'is_tiled'))


def _full_tiff_preview_page(page) -> bool:
    """Whether the bounded preview of this page decodes the complete page anyway."""
    photometric = getattr(page, 'photometric', 1)
    photometric = 1 if photometric is None else int(photometric)
    samples = int(getattr(page, 'samplesperpixel', 1) or 1)
    dtype = np.dtype(getattr(page, 'dtype', np.uint8))
    return (int(getattr(page, 'compression', 1) or 1) == 5 and photometric in (1, 2)
            and int(getattr(page, 'planarconfig', 1) or 1) == 1
            and not getattr(page, 'extrasamples', ())
            and samples == (3 if photometric == 2 else 1)
            and int(getattr(page, 'bitspersample', dtype.itemsize * 8) or 0) == dtype.itemsize * 8
            and _prefer_eager_opencv_lzw(page))


_LARGE_COMPRESSED_SEGMENT_CAP = 512 * 1024 * 1024


def _tiff_segment_budget(page, channels, itemsize, extra=0):
    seg_h = page.tilelength if page.is_tiled else min(page.imagelength, page.rowsperstrip)
    seg_w = page.tilewidth if page.is_tiled else page.imagewidth
    return seg_h, seg_w, seg_h * seg_w * channels * itemsize * 4 + max(page.databytecounts, default=0) * 2 + extra


def _admit_large_compressed_segment(page, channels, itemsize):
    """Admit a single oversized compressed TIFF strip/tile when machine RAM safely covers it."""
    from core import source_frames as _sf
    if int(getattr(page, 'compression', 1) or 1) == 1:
        return None
    if _sf.PREVIEW_DECODE_BUDGET != 32 * 1024 * 1024:
        return None
    seg_h = page.tilelength if page.is_tiled else min(page.imagelength, page.rowsperstrip)
    seg_w = page.tilewidth if page.is_tiled else page.imagewidth
    need = seg_h * seg_w * channels * itemsize * 2 + max(page.databytecounts, default=0)
    if need > _LARGE_COMPRESSED_SEGMENT_CAP:
        return None
    try:
        from core.resource_policy import probe_memory, ram_budget, require_memory
        if ram_budget(probe_memory()) < need * 2:
            return None
        require_memory(need)
    except (MemoryError, OSError, ValueError):
        return None
    return need


def _check_opencv_lzw_alpha(page, should_cancel):
    from core import source_frames as _sf
    from core.image_loader import UnsupportedTransparency
    _sf._check_preview_cancel(should_cancel)
    if isinstance(_opencv_tiff_preview(page), _sf._UnavailablePreview):
        raise UnsupportedTransparency('TIFF alpha cannot be safely validated within the preview budget')
    _sf._check_preview_cancel(should_cancel)


def _validate_tiff_alpha(page, should_cancel=None, *, build_preview=False):
    from core import source_frames as _sf
    from core._tiff_compat import (tiff_alpha_channels, tiff_untagged_extra_channel,
                                   tiff_untagged_mono_extra)
    alpha_channels = tiff_alpha_channels(page)
    if not alpha_channels:
        return None
    samples, separate, dtype = int(page.samplesperpixel), page.planarconfig == 2, np.dtype(page.dtype)
    from core.image_loader import UnsupportedTransparency
    if dtype.kind != 'u' or dtype.itemsize not in (1, 2):
        raise UnsupportedTransparency('Unsupported TIFF alpha sample type')
    opaque = np.iinfo(dtype).max
    untagged_rgb4 = tiff_untagged_extra_channel(page) and not separate and alpha_channels == (3,)
    untagged_mono2 = tiff_untagged_mono_extra(page) and not separate and alpha_channels == (1,)
    untagged_padding = untagged_rgb4 or untagged_mono2
    if page.is_memmappable:
        mapped = page.asarray(out='memmap')
        all_opaque, all_zero, has_rgb = True, untagged_padding, False
        for alpha in alpha_channels:
            for y in range(0, page.imagelength, 128):
                _sf._check_preview_cancel(should_cancel)
                band = mapped[alpha, y:y + 128, :] if separate else mapped[y:y + 128, :, alpha]
                if int(np.min(band)) != opaque:
                    all_opaque = False
                    if not (all_zero and int(np.max(band)) == 0):
                        raise UnsupportedTransparency('Transparent TIFF pages are unsupported')
                    signal = mapped[y:y + 128, :, :3] if untagged_rgb4 else mapped[y:y + 128, :, 0]
                    if not has_rgb and int(np.max(signal)) > 0:
                        has_rgb = True
                else:
                    all_zero = False
        if not all_opaque and not (all_zero and has_rgb):
            raise UnsupportedTransparency('Transparent TIFF pages are unsupported')
        return None
    if (int(getattr(page, 'compression', 1) or 1) == 5 and samples == 4 and not separate
            and not untagged_rgb4 and _prefer_eager_opencv_lzw(page)):
        _check_opencv_lzw_alpha(page, should_cancel)
        return None
    segment_h, segment_w, working = _tiff_segment_budget(page, samples, dtype.itemsize)
    large_segment = False
    if working > _sf.PREVIEW_DECODE_BUDGET:
        large_need = _admit_large_compressed_segment(page, samples, dtype.itemsize)
        if large_need is None:
            raise UnsupportedTransparency('TIFF alpha cannot be safely validated within the preview budget')
        large_segment = True
    else:
        from core.resource_policy import require_memory
        require_memory(working)
    preview = None
    capture_preview = (
        build_preview and large_segment and not separate
        and int(getattr(page, 'photometric', 1) or 1) == 2
        and int(getattr(page, 'bitspersample', dtype.itemsize * 8) or 0) == dtype.itemsize * 8
    )
    step = max(1, math.ceil(max(page.imagelength, page.imagewidth) / _sf.PREVIEW_EDGE)) if capture_preview else 1
    small = (np.zeros((math.ceil(page.imagelength / step), math.ceil(page.imagewidth / step), 3), dtype=dtype)
             if capture_preview else None)
    all_opaque, all_zero, has_rgb = True, untagged_padding, False
    try:
        for segment, position, _ in page.segments(maxworkers=_sf._tiff_workers.get() if large_segment else 1, buffersize=0):
            _sf._check_preview_cancel(should_cancel)
            plane, _, y, x, _ = position
            if separate and plane not in alpha_channels:
                continue
            if segment is None:
                if page.nodata == opaque:
                    all_zero = False
                    continue
                raise UnsupportedTransparency('TIFF alpha segment is missing')
            hh, ww = min(segment_h, page.imagelength - y), min(segment_w, page.imagewidth - x)
            if hh <= 0 or ww <= 0:
                continue
            if separate:
                if int(np.min(segment[:, :hh, :ww, 0])) != opaque:
                    raise UnsupportedTransparency('Transparent TIFF pages are unsupported')
            else:
                for alpha in alpha_channels:
                    ap = segment[:, :hh, :ww, alpha]
                    if int(np.min(ap)) != opaque:
                        all_opaque = False
                        if not (all_zero and int(np.max(ap)) == 0):
                            raise UnsupportedTransparency('Transparent TIFF pages are unsupported')
                        signal = (segment[:, :hh, :ww, :3] if untagged_rgb4
                                  else segment[:, :hh, :ww, 0])
                        if not has_rgb and int(np.max(signal)) > 0:
                            has_rgb = True
                    else:
                        all_zero = False
                if small is not None:
                    y0, x0 = (-y) % step, (-x) % step
                    sampled = segment[0, y0:hh:step, x0:ww:step, :3]
                    sy, sx = (y + y0) // step, (x + x0) // step
                    sh, sw = min(sampled.shape[0], small.shape[0] - sy), min(sampled.shape[1], small.shape[1] - sx)
                    if sh > 0 and sw > 0:
                        small[sy:sy + sh, sx:sx + sw] = sampled[:sh, :sw]
    except UnsupportedTransparency:
        raise
    except (ImportError, ValueError) as exc:
        if samples != 4 or separate or untagged_rgb4:
            raise UnsupportedTransparency('TIFF alpha cannot be validated without a TIFF codec') from exc
        _check_opencv_lzw_alpha(page, should_cancel)
        return None
    if not all_opaque and not (all_zero and has_rgb):
        raise UnsupportedTransparency('Transparent TIFF pages are unsupported')
    if small is not None:
        from core.image_loader import rgb_to_bgr
        preview = _sf._orient(np.ascontiguousarray(rgb_to_bgr(np.ascontiguousarray(small))), _tiff_orientation(page))
    return preview


def _read_uncompressed_tiff_preview(page, step, channels, separate, should_cancel):
    """Row-seek strided preview for uncompressed strip TIFFs that cannot be memmapped (e.g. odd offset or big-endian)."""
    from core import source_frames as _sf

    comp = getattr(page, 'compression', None)
    if (comp is None or int(comp) != 1 or page.is_tiled
            or getattr(page, 'fillorder', 1) != 1 or page.bitspersample not in (8, 16)
            or not page.dataoffsets or not page.databytecounts):
        return None
    h, w = int(page.imagelength), int(page.imagewidth)
    rps = int(page.rowsperstrip or h)
    if rps <= 0 or h <= 0 or w <= 0:
        return None
    strips_per_plane = math.ceil(h / rps)
    planes = channels if separate else 1
    if len(page.dataoffsets) < strips_per_plane * planes or len(page.databytecounts) < strips_per_plane * planes:
        return None
    stored_dtype = np.dtype(page.dtype).newbyteorder(page.parent.byteorder)
    row_samples = w if separate else w * channels
    row_bytes = row_samples * stored_dtype.itemsize
    fh = page.parent.filehandle
    file_size = int(getattr(fh, 'size', 0) or 0)
    out_h, out_w = math.ceil(h / step), math.ceil(w / step)
    from core.resource_policy import require_memory
    require_memory(out_h * out_w * channels * np.dtype(page.dtype).itemsize * 4 + row_bytes * 4)
    small = np.empty((out_h, out_w, channels), dtype=page.dtype)
    for plane in range(planes):
        for out_y, y in enumerate(range(0, h, step)):
            _sf._check_preview_cancel(should_cancel)
            strip_idx = plane * strips_per_plane + (y // rps)
            local_y = y % rps
            bc = int(page.databytecounts[strip_idx])
            base_off = int(page.dataoffsets[strip_idx])
            if base_off <= 0 or (local_y + 1) * row_bytes > bc:
                return None
            pos = base_off + local_y * row_bytes
            if file_size and pos + row_bytes > file_size:
                return None
            fh.seek(pos)
            raw = fh.read(row_bytes)
            if len(raw) != row_bytes:
                return None
            row = np.frombuffer(raw, dtype=stored_dtype)
            if separate:
                small[out_y, :, plane] = row[::step]
            else:
                small[out_y] = row.reshape(w, channels)[::step]
    return small


def _large_compressed_tiff_preview(page, path, h, w, orientation, working, should_cancel):
    from core import source_frames as _sf
    if _admit_large_compressed_segment(page, int(page.samplesperpixel), np.dtype(page.dtype).itemsize) is None:
        return None
    from core.image_loader import UnsupportedColorSpace, UnsupportedDepth, UnsupportedTransparency
    from core._tiff_compat import decode_tiff_page_compat
    try:
        image = decode_tiff_page_compat(path, page, maxworkers=_sf._tiff_workers.get(), preserve_grayscale=False)
    except (UnsupportedTransparency, UnsupportedColorSpace, UnsupportedDepth):
        raise
    except (KeyError, ImportError, OSError, ValueError, MemoryError):
        return None
    _sf._check_preview_cancel(should_cancel)
    if image is None:
        return None
    return _sf._small(image)


def _tiff_preview(page, should_cancel=None):
    from core import source_frames as _sf
    _sf._check_preview_cancel(should_cancel)
    h, w = page.imagelength, page.imagewidth
    step, channels, separate = max(1, math.ceil(max(h, w) / _sf.PREVIEW_EDGE)), page.samplesperpixel, page.planarconfig == 2
    if channels < 1:
        raise ValueError('Unsupported TIFF sample/planar layout')
    orientation = _tiff_orientation(page)
    from core.image_loader import UnsupportedColorSpace, UnsupportedTransparency, tiff_palette_bgr, validate_tiff_page
    from core._tiff_compat import decode_tiff_page_compat, normalize_tiff_samples, tiff_page_needs_compat
    path = page.parent.filehandle.path
    cmyk, palette = validate_tiff_page(path, page), int(page.photometric) == 3
    if _full_tiff_preview_page(page):
        return _opencv_tiff_preview(page)
    from core.resource_policy import require_memory
    itemsize = np.dtype(page.dtype).itemsize
    small_bytes = math.ceil(h / step) * math.ceil(w / step) * channels * itemsize * (4 if palette else 1)
    bits = int(getattr(page, 'bitspersample', 8) or 0)
    if bits in (10, 12, 14) and not palette and h * w * channels * itemsize * 4 <= _sf.PREVIEW_DECODE_BUDGET:
        try:
            full = decode_tiff_page_compat(path, page, maxworkers=1, preserve_grayscale=False)
        except (UnsupportedTransparency, UnsupportedColorSpace):
            raise
        except (KeyError, ImportError, OSError, ValueError, MemoryError):
            full = None
        if full is not None:
            _sf._check_preview_cancel(should_cancel)
            return _sf._small(full)
    if page.is_memmappable:
        require_memory(small_bytes * 4)
        mapped = page.asarray(out='memmap')
        sampled = mapped[:, ::step, ::step].transpose(1, 2, 0) if separate else mapped[::step, ::step]
        small = np.array(sampled if sampled.ndim == 3 else sampled[:, :, None], copy=True)
        del sampled, mapped
    elif (uncompressed := _read_uncompressed_tiff_preview(page, step, channels, separate, should_cancel)) is not None:
        small = uncompressed
    else:
        _, _, working = _tiff_segment_budget(page, channels, itemsize, small_bytes)
        if working > _sf.PREVIEW_DECODE_BUDGET:
            if (preview := _large_compressed_tiff_preview(page, path, h, w, orientation, working, should_cancel)) is not None:
                return preview
            logger.warning('TIFF preview segment exceeds budget need=%d budget=%d', working, _sf.PREVIEW_DECODE_BUDGET)
            return _sf._orient(_sf._unavailable_preview(w, h), orientation)
        require_memory(working)
        small = np.full((math.ceil(h / step), math.ceil(w / step), channels), page.nodata if channels == 2 else 0, dtype=page.dtype)
        try:
            for segment, position, _ in page.segments(maxworkers=1, buffersize=0):
                _sf._check_preview_cancel(should_cancel)
                if segment is None:
                    continue
                plane, _, y, x, _ = position
                y0, x0 = (-y) % step, (-x) % step
                sampled = segment[0][y0::step, x0::step]
                sy, sx = (y + y0) // step, (x + x0) // step
                hh, ww = min(sampled.shape[0], small.shape[0] - sy), min(sampled.shape[1], small.shape[1] - sx)
                if hh > 0 and ww > 0:
                    small[sy:sy + hh, sx:sx + ww, slice(plane, plane + 1) if separate else slice(None)] = sampled[:hh, :ww]
        except (ImportError, ValueError):
            if cmyk or palette or channels == 2:
                raise
            if tiff_page_needs_compat(page):
                preview = _large_compressed_tiff_preview(page, path, h, w, orientation,
                                                         max(_sf.PREVIEW_DECODE_BUDGET, h * w * channels * itemsize * 4),
                                                         should_cancel)
                if preview is not None:
                    return preview
            return _opencv_tiff_preview(page)
    if palette:
        return _sf._orient(tiff_palette_bgr(page, small[:, :, 0]), orientation)
    result = normalize_tiff_samples(page, small, path=path, preserve_grayscale=False, already_channels_last=True)
    return _sf._orient(result, orientation)


def _matching_tiff_previews(page, following, should_cancel):
    from itertools import chain
    from core import source_frames as _sf
    orientation = _tiff_orientation(page)
    min_untagged_edge = min(512, max(page.imagewidth, page.imagelength) // 2)
    try:
        _, _, working = _tiff_segment_budget(page, int(page.samplesperpixel), np.dtype(page.dtype).itemsize)
        if (not getattr(page, 'is_memmappable', False)
                and int(getattr(page, 'compression', 1) or 1) != 1
                and working > _sf.PREVIEW_DECODE_BUDGET):
            min_untagged_edge = min(min_untagged_edge, 128)
    except (AttributeError, TypeError, ValueError):
        pass
    for c in chain(page.pages or (), following):
        _sf._check_preview_cancel(should_cancel)
        if (is_tiff_auxiliary_page(c, page, page_index=1) and not getattr(c, 'is_mask', False)
                and (getattr(c, 'is_reduced', False) or max(c.imagewidth, c.imagelength) >= min_untagged_edge)
                and 0 < c.imagewidth <= page.imagewidth and 0 < c.imagelength <= page.imagelength
                and abs(c.imagewidth * page.imagelength - c.imagelength * page.imagewidth) <= max(page.imagewidth, page.imagelength)
                and c.samplesperpixel == page.samplesperpixel and c.photometric == page.photometric
                and ('Orientation' not in c.tags or _tiff_orientation(c) == orientation)):
            yield c


def _tiff_embedded_preview(page, candidates, should_cancel):
    from core import source_frames as _sf
    orientation = _tiff_orientation(page)
    for candidate in sorted((p for p in _matching_tiff_previews(page, candidates, should_cancel) if int(p.compression) != 5),
                            key=lambda p: p.imagewidth * p.imagelength, reverse=True):
        _sf._check_preview_cancel(should_cancel)
        if (preview := _sf._try_page_preview(candidate, orientation, should_cancel, use_page_orientation=True)) is not None:
            return preview
    return None


def _tiff_scan_entries(pages, page_index, header_only, should_cancel):
    from core import source_frames as _sf
    selected = page_index if isinstance(page_index, frozenset) else None
    if (selected is not None and not selected) or (selected is None and page_index is not None and page_index < -1):
        return
    last_selected, entries = (max(selected) if selected is not None else page_index), enumerate(pages)
    primary = None

    def next_entry():
        _sf._check_preview_cancel(should_cancel)
        return next(entries, None)
    entry = next_entry()
    while entry is not None:
        index, page = entry
        include = index in selected if selected is not None else page_index in (None, -1, index)
        auxiliary = is_tiff_auxiliary_page(page, primary, page_index=index)
        if not auxiliary and primary is None:
            primary = page
        if include and not auxiliary:
            following = []
            if not header_only:
                entry = next_entry()
                while entry is not None and is_tiff_auxiliary_page(entry[1], primary, page_index=entry[0]):
                    if not getattr(entry[1], 'is_mask', False):
                        following.append(entry[1])
                    entry = next_entry()
            yield index, page, following
            if index == last_selected or page_index == -1:
                return
            if not header_only:
                continue
        elif index == last_selected:
            return
        entry = next_entry()


def _append_tiff_px_size(tif, out_list, *, append_none=False):
    if out_list is None:
        return
    if tif is not None and getattr(tif, 'pages', None):
        from utils.scalebar import _calibration_from_tags, _rational
        try:
            tags = tif.pages[0].tags
            desc = tags[270].value if 270 in tags else ''
            if isinstance(desc, bytes):
                desc = desc.decode('latin-1')
            out_list.append(_calibration_from_tags(
                str(desc or ''), _rational(tags[282].value) if 282 in tags else None, int(tags[296].value) if 296 in tags else 2))
            return
        except (OSError, ValueError, TypeError, EOFError):
            pass
    if append_none:
        out_list.append(None)


def _record_scan_metadata(metadata_out, profiles_out, exif, profile):
    if metadata_out is not None:
        metadata_out.append((exif, profile))
    if profiles_out is not None:
        profiles_out.append(profile)


def _eager_tiff_page_preview(tif, path, index, page, orientation, scale, should_cancel):
    """Decode one page for its bounded preview and, when exact, for later resolution."""
    from core import source_frames as _sf
    if (orientation != 1 or scale != 1.0 or not _full_tiff_preview_page(page)
            or _opencv_tiff_preview_bytes(page) > _sf.PREVIEW_DECODE_BUDGET):
        return _sf._tiff_preview(page, should_cancel), None
    from core.image_loader import (UnsupportedColorSpace, UnsupportedDepth, UnsupportedTransparency,
                                   decode_tiff_page)
    from core.resource_policy import require_memory
    require_memory(_opencv_tiff_preview_bytes(page))
    try:
        full = decode_tiff_page(path, index, maxworkers=_sf._tiff_workers.get(), tif=tif)
    except (UnsupportedTransparency, UnsupportedColorSpace, UnsupportedDepth):
        raise
    except (OSError, ValueError):
        return _sf._tiff_preview(page, should_cancel), None
    _sf._check_preview_cancel(should_cancel)
    return _sf._small(_sf._normalize_preview_bgr(full, 'TIFF pages')), full


def _scan_tiff(tif, path, stamp, scale, header_only, page_index, should_cancel, metadata_out, px_size_out, profiles_out):
    from core import source_frames as _sf
    from core.image_loader import UnsupportedColorSpace, _safe_exif_bytes, _tiff_page_exif, _tiff_page_profile, strip_tiff_page_bytes, validate_tiff_page
    from utils.image_utils import SourceExifTooLarge
    _append_tiff_px_size(tif, px_size_out)
    frames, profile_cache = [], ({} if profiles_out is not None else None)
    for index, page, following in _tiff_scan_entries(tif.pages, page_index, header_only, should_cancel):
        validated_preview = None
        if not validate_tiff_page(path, page):
            validated_preview = _sf._validate_tiff_alpha(page, should_cancel, build_preview=not header_only)
        orientation = _tiff_orientation(page)
        w, h = _sf._orient_dims(page.imagewidth, page.imagelength, orientation)
        preview, full = None, None
        if not header_only:
            preview = _tiff_embedded_preview(page, following, should_cancel)
            if preview is None:
                preview = validated_preview
            if preview is None:
                preview, full = _eager_tiff_page_preview(tif, path, index, page, orientation, scale, should_cancel)
        _sf._check_preview_cancel(should_cancel)
        strip_bytes = strip_tiff_page_bytes(page, tif.filehandle.size) if orientation == 1 and scale == 1.0 else 0
        from core._fast_header_scan import tiff_direct_hint_from_page
        direct_hint = tiff_direct_hint_from_page(tif, page, orientation, scale)
        frame = _sf._make_source_frame(
            path, index, h, w, 3, np.dtype(page.dtype), preview, stamp, scale, orientation,
            grayscale=(page.samplesperpixel in (1, 2) and page.photometric in (0, 1)),
            _tiff_strip_bytes=strip_bytes, _direct_tiff_hint=direct_hint)
        frames.append(frame)
        if full is not None and frame.shape == full.shape and frame.dtype == full.dtype:
            _sf._retain_resolved_pixels(frame, full)
        del preview, full
        if metadata_out is not None or profiles_out is not None:
            try:
                raw_exif = _tiff_page_exif(tif, page, path) if metadata_out is not None else b''
                profile = _tiff_page_profile(path, page, cache=profile_cache)
            except (SourceExifTooLarge, UnsupportedColorSpace, InterruptedError):
                raise
            except (OSError, ValueError, TypeError, EOFError):
                raw_exif, profile = b'', b''
            _record_scan_metadata(metadata_out, profiles_out, _safe_exif_bytes(path, raw_exif), profile)
    return frames
