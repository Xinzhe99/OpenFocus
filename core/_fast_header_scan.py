"""Fast single-open binary header scanners for baseline JPEG, opaque PNG, and classic single-page TIFF.

All scanners return ``None`` on any non-trivial layout (progressive/CMYK JPEG,
alpha/palette/tRNS/APNG PNG, BigTIFF, multi-page/tiled/alpha/float/DNG TIFF,
or complex EXIF) so ``scan_source`` falls back cleanly to Pillow or ``tifffile``
with identical validation contracts.
"""
from __future__ import annotations

import mmap
import os
import struct
import sys
import zlib

import numpy as np

from core._tiff_compat import TIFF_EXTENSIONS

_HEADER_PARSE_ERRORS = (struct.error, ValueError, TypeError, OverflowError, IndexError)

_JPEG_SIMPLE_MARKERS = frozenset((0xC4, 0xDB, 0xDD, 0xFE))
_TIFF_TYPE_SIZES = {1: 1, 2: 1, 3: 2, 4: 4, 5: 8, 6: 1, 7: 1, 8: 2, 9: 4, 10: 8, 11: 4, 12: 8}
_TIFF_EXIF_TAGS = frozenset((270, 271, 272, 274, 282, 283, 296, 305, 306, 315, 33432, 34665, 34853))
_NATIVE_ENDIAN = "<" if sys.byteorder == "little" else ">"
_NATIVE_UNAVAILABLE = object()


def _native_header_module():
    """Return ``core._openfocus_native`` when all fast header scanners are exported."""
    try:
        from core._native import load_native
        module = load_native()
    except (ImportError, OSError):
        return None
    names = (
        "of_fast_scan_jpeg_header", "of_fast_scan_tiff_header",
        "of_fast_scan_png_header", "of_fast_is_dng_tiff",
    )
    if module is None or not all(callable(getattr(module, name, None)) for name in names):
        return None
    return module


def _checked_exif_bytes(path: str, raw: bytes, limit: int) -> bytes:
    """Enforce the EXIF snapshot budget on already-sanitized bytes."""
    if len(raw) > limit:
        from utils.image_utils import SourceExifTooLarge
        raise SourceExifTooLarge(path, len(raw), limit)
    return raw


def _parse_exif_orientation(payload: bytes | memoryview) -> int:
    """Read EXIF IFD0 Orientation (tag 274) from raw APP1 ``Exif\\0\\0`` payload."""
    if len(payload) < 14 or payload[:6] != b"Exif\x00\x00":
        return 1
    tiff = memoryview(payload)[6:]
    if len(tiff) < 8:
        return 1
    order = bytes(tiff[:2])
    if order == b"II":
        endian = "<"
    elif order == b"MM":
        endian = ">"
    else:
        return 1
    if struct.unpack_from(f"{endian}H", tiff, 2)[0] != 42:
        return 1
    ifd0 = struct.unpack_from(f"{endian}I", tiff, 4)[0]
    if ifd0 + 2 > len(tiff):
        return 1
    count = struct.unpack_from(f"{endian}H", tiff, ifd0)[0]
    if count > 256 or ifd0 + 2 + count * 12 > len(tiff):
        return 1
    for i in range(count):
        off = ifd0 + 2 + i * 12
        tag, ftype, cnt = struct.unpack_from(f"{endian}HHI", tiff, off)
        if tag == 274 and ftype == 3 and cnt == 1:
            val = int(struct.unpack_from(f"{endian}H", tiff, off + 8)[0])
            return val if 1 <= val <= 8 else 1
    return 1


def _sanitize_exif_payload(path: str, exif_payload: bytes) -> bytes | None:
    """Parse and sanitize a raw ``Exif\\0\\0`` payload, returning ``None`` on fallback."""
    from core.image_loader import PIL_AVAILABLE, PILImage, _EXIF_SNAPSHOT_LIMIT, _sanitize_exif
    if not PIL_AVAILABLE:
        return None
    if len(exif_payload) > _EXIF_SNAPSHOT_LIMIT:
        from utils.image_utils import SourceExifTooLarge
        raise SourceExifTooLarge(path, len(exif_payload), _EXIF_SNAPSHOT_LIMIT)
    try:
        src_exif = PILImage.Exif()
        src_exif.load(exif_payload)
        clean_exif = _sanitize_exif(src_exif)
        return _checked_exif_bytes(path, clean_exif.tobytes() if clean_exif is not None else b"", _EXIF_SNAPSHOT_LIMIT)
    except (OSError, ValueError, TypeError, struct.error, KeyError, SyntaxError):
        return None


def _native_jpeg_scan(path: str, metadata_out, profiles_out):
    """Run the C++ JPEG header scan over the already-open source descriptor."""
    module = _native_header_module()
    if module is None:
        return _NATIVE_UNAVAILABLE
    try:
        with open(path, "rb") as stream:
            st = os.fstat(stream.fileno())
            stamp = (st.st_size, st.st_mtime_ns)
            result = module.of_fast_scan_jpeg_header(
                stream.fileno(), st.st_size, metadata_out is not None,
                metadata_out is not None or profiles_out is not None,
            )
            if result is None:
                return None
            (raw_w, raw_h, components, orientation, sequential, single_scan,
             has_exif, exif_payload, has_icc, icc_raw) = result
            st2 = os.fstat(stream.fileno())
            if (st2.st_size, st2.st_mtime_ns) != stamp:
                raise OSError(f"Source changed while reading its preview: {path}")
    except OSError:
        raise
    except (TypeError, ValueError, RuntimeError, OverflowError, IndexError):
        return _NATIVE_UNAVAILABLE
    if not sequential or raw_w <= 0 or raw_h <= 0 or components not in (1, 3):
        return None
    return (
        raw_w, raw_h, components, orientation, bool(single_scan), stamp,
        bytes(exif_payload) if has_exif else None,
        bytes(icc_raw) if has_icc and (metadata_out is not None or profiles_out is not None) else b"",
    )


def _complete_jpeg_scan(path, raw_w, raw_h, components, orientation, single_scan, stamp, scale,
                        should_cancel, metadata_out, profiles_out, exif_payload, icc_raw):
    from core.image_loader import _display_profile
    from core.source_frames import (
        _check_preview_cancel, _make_source_frame, _orient_dims, _record_scan_metadata,
    )
    exif_bytes = b""
    if metadata_out is not None and exif_payload is not None:
        parsed_exif = _sanitize_exif_payload(path, exif_payload)
        if parsed_exif is None:
            return None
        exif_bytes = parsed_exif
    profile = _display_profile(path, icc_raw, False) if (metadata_out is not None or profiles_out is not None) else b""
    if metadata_out is not None:
        _record_scan_metadata(metadata_out, profiles_out, exif_bytes, profile)
    elif profiles_out is not None:
        profiles_out.append(profile)

    width, height = _orient_dims(raw_w, raw_h, orientation)
    _check_preview_cancel(should_cancel)
    frame = _make_source_frame(
        path, 0, height, width, 3, np.dtype(np.uint8), None, stamp, scale, orientation,
        grayscale=(components == 1), _jpeg_components=components, _jpeg_single_scan=bool(single_scan),
    )
    return [frame], stamp


def fast_scan_jpeg_header(path: str, scale: float, should_cancel, metadata_out, profiles_out):
    """Single-open header scan for baseline 8-bit grayscale/RGB JPEGs.

    Returns ``(SourceFrame, stamp)`` or ``None`` to fall back to Pillow.
    """
    if scale != 1.0:
        return None
    from core.source_frames import _check_preview_cancel
    _check_preview_cancel(should_cancel)
    native = _native_jpeg_scan(path, metadata_out, profiles_out)
    if native is not _NATIVE_UNAVAILABLE:
        if native is None:
            return None
        raw_w, raw_h, components, orientation, single_scan, stamp, exif_payload, icc_raw = native
        return _complete_jpeg_scan(
            path, raw_w, raw_h, components, orientation, single_scan, stamp, scale, should_cancel,
            metadata_out, profiles_out, exif_payload, icc_raw,
        )
    return _scan_jpeg_header_python(path, scale, should_cancel, metadata_out, profiles_out)


def _scan_jpeg_header_python(path: str, scale: float, should_cancel, metadata_out, profiles_out):
    """Pure-Python JPEG header scan fallback (used when the native extension is absent)."""
    try:
        with open(path, "rb") as stream:
            st = os.fstat(stream.fileno())
            stamp = (st.st_size, st.st_mtime_ns)
            buf = stream.read(65536)
            if len(buf) < 4 or buf[0] != 0xFF or buf[1] != 0xD8:
                return None
            pos = 2
            orientation = 1
            raw_w = raw_h = components = 0
            sequential = False
            single_scan = False
            exif_payload = None
            seen_exif = False
            icc_chunks: dict[int, bytes] = {}
            icc_total = 0

            while True:
                if pos + 4 > len(buf):
                    more = stream.read(65536)
                    if not more:
                        return None
                    buf += more
                    if len(buf) > 4 * 1024 * 1024:
                        return None
                if buf[pos] != 0xFF:
                    return None
                while pos < len(buf) and buf[pos] == 0xFF:
                    pos += 1
                if pos >= len(buf):
                    return None
                code = buf[pos]
                pos += 1
                if code == 0xD9 or code == 0x00:
                    return None
                if 0xD0 <= code <= 0xD7 or code == 0x01:
                    continue
                if pos + 2 > len(buf):
                    more = stream.read(65536)
                    if not more:
                        return None
                    buf += more
                seg_len = (buf[pos] << 8) | buf[pos + 1]
                if seg_len < 2:
                    return None
                end = pos + seg_len
                while end > len(buf):
                    need = max(65536, end - len(buf))
                    more = stream.read(need)
                    if not more:
                        return None
                    buf += more
                    if len(buf) > 4 * 1024 * 1024:
                        return None
                body_start = pos + 2
                if code == 0xDA:  # SOS
                    if not sequential or raw_w <= 0 or raw_h <= 0:
                        return None
                    ncomp = buf[body_start] if body_start < end else 0
                    single_scan = (seg_len == 6 + 2 * components and ncomp == components)
                    break
                if code in (0xC0, 0xC1):  # SOF0 / SOF1 (baseline / extended sequential)
                    if sequential or seg_len < 8:
                        return None
                    precision = buf[body_start]
                    if precision != 8:
                        return None
                    raw_h = (buf[body_start + 1] << 8) | buf[body_start + 2]
                    raw_w = (buf[body_start + 3] << 8) | buf[body_start + 4]
                    components = buf[body_start + 5]
                    if raw_w <= 0 or raw_h <= 0 or components not in (1, 3):
                        return None
                    sequential = True
                elif 0xC2 <= code <= 0xCF and code not in (0xC4, 0xC8, 0xCC):
                    # Progressive / lossless / arithmetic SOF -> fallback to Pillow
                    return None
                elif code == 0xE1:  # APP1
                    seg = memoryview(buf)[body_start:end]
                    if len(seg) >= 6 and seg[:6] == b"Exif\x00\x00":
                        if not seen_exif:
                            seen_exif = True
                            orientation = _parse_exif_orientation(seg)
                            if metadata_out is not None:
                                exif_payload = bytes(seg)
                elif code == 0xE2:  # APP2 (ICC_PROFILE)
                    seg = memoryview(buf)[body_start:end]
                    if len(seg) >= 14 and seg[:12] == b"ICC_PROFILE\x00":
                        seq_no, total_no = seg[12], seg[13]
                        if seq_no < 1 or total_no < 1 or seq_no > total_no:
                            return None
                        if icc_total and icc_total != total_no:
                            return None
                        icc_total = total_no
                        icc_chunks[seq_no] = bytes(seg[14:])
                elif code not in _JPEG_SIMPLE_MARKERS and not (0xE0 <= code <= 0xEF):
                    return None
                pos = end

            st2 = os.fstat(stream.fileno())
            if (st2.st_size, st2.st_mtime_ns) != stamp:
                raise OSError(f"Source changed while reading its preview: {path}")
    except _HEADER_PARSE_ERRORS:
        return None

    if not sequential or raw_w <= 0 or raw_h <= 0 or components not in (1, 3):
        return None
    if icc_total and len(icc_chunks) != icc_total:
        return None
    icc_raw = b"".join(icc_chunks[i] for i in range(1, icc_total + 1)) if icc_total else b""
    return _complete_jpeg_scan(
        path, raw_w, raw_h, components, orientation, single_scan, stamp, scale, should_cancel,
        metadata_out, profiles_out, exif_payload, icc_raw,
    )


def _tiff_read_values(stream, endian: str, ftype: int, count: int, val_bytes: bytes, file_size: int):
    esize = _TIFF_TYPE_SIZES.get(ftype)
    if esize is None or count <= 0:
        return None
    total = esize * count
    if total <= 4:
        raw = val_bytes[:total]
    else:
        offset = struct.unpack(f"{endian}I", val_bytes)[0]
        if offset + total > file_size:
            return None
        stream.seek(offset)
        raw = stream.read(total)
        if len(raw) != total:
            return None
    if ftype == 1 or ftype == 7:
        return raw
    if ftype == 2:
        return raw.rstrip(b"\x00").decode("latin-1", errors="replace")
    if ftype == 3:
        return struct.unpack(f"{endian}{count}H", raw)
    if ftype == 4:
        return struct.unpack(f"{endian}{count}I", raw)
    if ftype == 5:
        nums = struct.unpack(f"{endian}{count * 2}I", raw)
        return tuple((nums[i], nums[i + 1]) for i in range(0, count * 2, 2))
    return None


def _native_tiff_scan(path: str, metadata_out, px_size_out, profiles_out):
    """Run the C++ TIFF IFD0 header scan over the already-open source descriptor."""
    module = _native_header_module()
    if module is None:
        return _NATIVE_UNAVAILABLE
    from core.image_loader import _EXIF_SNAPSHOT_LIMIT, _OPENCV_DECODE_LIMIT_OVERRIDES
    opencv_env_clear = not any(name in os.environ for name in _OPENCV_DECODE_LIMIT_OVERRIDES)
    try:
        with open(path, "rb") as stream:
            st = os.fstat(stream.fileno())
            file_size = st.st_size
            stamp = (file_size, st.st_mtime_ns)
            result = module.of_fast_scan_tiff_header(
                stream.fileno(), file_size, metadata_out is not None,
                metadata_out is not None or profiles_out is not None,
                px_size_out is not None, opencv_env_clear,
            )
            if result is None:
                return None
            (big_endian, raw_w, raw_h, photometric, samples, compression, planar, fillorder,
             orientation, bps, has_exif_tags, ifd_off, has_icc, icc_raw, has_desc, desc_raw,
             has_xres, xres_value, resunit, strip_bytes, has_direct_hint, direct_offset) = result
            exif_bytes = b""
            if metadata_out is not None and has_exif_tags:
                from core.image_loader import (
                    PIL_AVAILABLE, PILImage, SourceExifTooLarge, _BoundedExifReader,
                    _ExifReadLimit, _sanitize_exif,
                )
                if not PIL_AVAILABLE:
                    return None
                src_exif = PILImage.Exif()
                src_exif.endian, src_exif.bigtiff = ("<" if not big_endian else ">"), False
                try:
                    src_exif.load_from_fp(_BoundedExifReader(stream), ifd_off)
                    clean_exif = _sanitize_exif(src_exif)
                    raw_exif = clean_exif.tobytes() if clean_exif is not None else b""
                except _ExifReadLimit as exc:
                    raise SourceExifTooLarge(path, exc.size, _EXIF_SNAPSHOT_LIMIT) from exc
                except (OSError, ValueError, TypeError, EOFError, KeyError, struct.error):
                    raw_exif = b""
                exif_bytes = _checked_exif_bytes(path, raw_exif, _EXIF_SNAPSHOT_LIMIT)
            direct_hint = None
            if has_direct_hint:
                from core.source_frames import _file_generation
                gen = _file_generation(stream)
                if gen is not None:
                    direct_hint = (int(direct_offset), gen)
            st2 = os.fstat(stream.fileno())
            if (st2.st_size, st2.st_mtime_ns) != stamp:
                raise OSError(f"Source changed while reading its preview: {path}")
    except OSError:
        raise
    except (TypeError, ValueError, RuntimeError, OverflowError, IndexError):
        return _NATIVE_UNAVAILABLE
    desc = bytes(desc_raw).decode("latin-1", errors="replace") if has_desc else ""
    xres = xres_value if has_xres else None
    icc_ready = bytes(icc_raw) if has_icc and (metadata_out is not None or profiles_out is not None) else b""
    return (
        stamp, raw_w, raw_h, orientation, bps, photometric, samples, strip_bytes, direct_hint,
        exif_bytes, icc_ready, desc, xres, int(resunit),
    )


def _complete_tiff_scan(path, scale, should_cancel, metadata_out, px_size_out, profiles_out,
                        stamp, raw_w, raw_h, orientation, bps, photometric, samples, strip_bytes,
                        direct_hint, exif_bytes, icc_raw, desc, xres, resunit):
    from core.image_loader import _display_profile
    from core.source_frames import (
        _check_preview_cancel, _make_source_frame, _orient_dims, _record_scan_metadata,
    )
    from utils.scalebar import _calibration_from_tags
    has_px = px_size_out is not None
    px_um = _calibration_from_tags(desc, xres, resunit) if has_px else None
    profile = _display_profile(path, icc_raw, False) if (metadata_out is not None or profiles_out is not None) else b""
    if has_px:
        px_size_out.append(px_um)
    if metadata_out is not None or profiles_out is not None:
        _record_scan_metadata(metadata_out, profiles_out, exif_bytes, profile)

    w, h = _orient_dims(raw_w, raw_h, orientation)
    _check_preview_cancel(should_cancel)
    dtype = np.dtype(np.uint8 if bps == 8 else np.uint16)
    frame = _make_source_frame(
        path, 0, h, w, 3, dtype, None, stamp, scale, orientation,
        grayscale=(photometric in (0, 1) and samples == 1),
        _tiff_strip_bytes=strip_bytes,
        _direct_tiff_hint=direct_hint,
    )
    return [frame], stamp


def fast_scan_tiff_header(path: str, scale: float, should_cancel, metadata_out, px_size_out, profiles_out):
    """Single-open IFD0 header scan for classic single-page RGB/Gray uint8/uint16 TIFFs.

    Returns ``(frames, stamp)`` or ``None`` to fall back to ``tifffile``.
    """
    if scale != 1.0:
        return None
    from core.source_frames import _check_preview_cancel
    _check_preview_cancel(should_cancel)
    native = _native_tiff_scan(path, metadata_out, px_size_out, profiles_out)
    if native is not _NATIVE_UNAVAILABLE:
        if native is None:
            return None
        return _complete_tiff_scan(
            path, scale, should_cancel, metadata_out, px_size_out, profiles_out, *native,
        )
    return _scan_tiff_header_python(path, scale, should_cancel, metadata_out, px_size_out, profiles_out)


def _scan_tiff_header_python(path: str, scale: float, should_cancel, metadata_out, px_size_out, profiles_out):
    """Pure-Python TIFF header scan fallback (used when the native extension is absent)."""
    from core.image_loader import (
        _PARALLEL_STRIP_MIN_PIXELS, _display_profile, _within_opencv_decode_limits,
    )
    from core.source_frames import (
        _check_preview_cancel, _file_generation, _make_source_frame, _orient_dims, _record_scan_metadata,
    )
    from utils.scalebar import _calibration_from_tags, _rational

    try:
        with open(path, "rb") as stream:
            st = os.fstat(stream.fileno())
            file_size = st.st_size
            stamp = (file_size, st.st_mtime_ns)
            hdr = stream.read(8)
            if len(hdr) < 8:
                return None
            order = hdr[:2]
            if order == b"II":
                endian = "<"
            elif order == b"MM":
                endian = ">"
            else:
                return None
            if struct.unpack_from(f"{endian}H", hdr, 2)[0] != 42:  # Classic TIFF only (not BigTIFF 43)
                return None
            ifd_off = struct.unpack_from(f"{endian}I", hdr, 4)[0]
            if ifd_off < 8 or ifd_off + 2 > file_size:
                return None
            stream.seek(ifd_off)
            cnt_raw = stream.read(2)
            if len(cnt_raw) < 2:
                return None
            n_entries = struct.unpack(f"{endian}H", cnt_raw)[0]
            if n_entries == 0 or n_entries > 256 or ifd_off + 2 + n_entries * 12 + 4 > file_size:
                return None
            entries_raw = stream.read(n_entries * 12 + 4)
            if len(entries_raw) < n_entries * 12 + 4:
                return None
            next_ifd = struct.unpack_from(f"{endian}I", entries_raw, n_entries * 12)[0]
            if next_ifd != 0:
                return None  # Multi-page TIFF -> fallback to tifffile

            tags: dict[int, tuple[int, int, bytes]] = {}
            for i in range(n_entries):
                off = i * 12
                tag, ftype, cnt = struct.unpack_from(f"{endian}HHI", entries_raw, off)
                if tag in (322, 323, 324, 325, 338, 50706):  # Tiled / ExtraSamples / DNG -> fallback
                    return None
                tags[tag] = (ftype, cnt, entries_raw[off + 8:off + 12])

            def get_int(tag, default=None):
                entry = tags.get(tag)
                if entry is None:
                    return default
                vals = _tiff_read_values(stream, endian, entry[0], entry[1], entry[2], file_size)
                if not isinstance(vals, tuple) or len(vals) != 1:
                    return None
                return int(vals[0])

            raw_w = get_int(256)
            raw_h = get_int(257)
            photometric = get_int(262)
            samples = get_int(277, 1)
            compression = get_int(259, 1)
            planar = get_int(284, 1)
            fillorder = get_int(266, 1)
            orientation = get_int(274, 1)
            if (not raw_w or not raw_h or raw_w <= 0 or raw_h <= 0
                    or photometric not in (0, 1, 2)
                    or samples != (3 if photometric == 2 else 1)
                    or compression not in (1, 5, 8, 32946, 32773)
                    or planar != 1 or fillorder != 1 or orientation is None):
                return None

            # BitsPerSample must be uniform 8 or 16
            bps_entry = tags.get(258)
            if bps_entry is None:
                return None
            bps_vals = _tiff_read_values(stream, endian, *bps_entry, file_size)
            if not isinstance(bps_vals, tuple) or len(bps_vals) != samples or len(set(bps_vals)) != 1:
                return None
            bps = int(bps_vals[0])
            if bps not in (8, 16):
                return None

            # SampleFormat absent or all 1 (uint)
            if (sf_entry := tags.get(339)) is not None:
                sf_vals = _tiff_read_values(stream, endian, *sf_entry, file_size)
                if not isinstance(sf_vals, tuple) or any(v != 1 for v in sf_vals):
                    return None

            exif_bytes = b""
            if metadata_out is not None and any(t in tags for t in _TIFF_EXIF_TAGS):
                from core.image_loader import (
                    PIL_AVAILABLE, PILImage, SourceExifTooLarge, _BoundedExifReader,
                    _EXIF_SNAPSHOT_LIMIT, _ExifReadLimit, _sanitize_exif,
                )
                if not PIL_AVAILABLE:
                    return None
                src_exif = PILImage.Exif()
                src_exif.endian, src_exif.bigtiff = endian, False
                try:
                    src_exif.load_from_fp(_BoundedExifReader(stream), ifd_off)
                    clean_exif = _sanitize_exif(src_exif)
                    raw_exif = clean_exif.tobytes() if clean_exif is not None else b""
                except _ExifReadLimit as exc:
                    raise SourceExifTooLarge(path, exc.size, _EXIF_SNAPSHOT_LIMIT) from exc
                except (OSError, ValueError, TypeError, EOFError, KeyError, struct.error):
                    raw_exif = b""
                exif_bytes = _checked_exif_bytes(path, raw_exif, _EXIF_SNAPSHOT_LIMIT)

            dtype = np.dtype(np.uint8 if bps == 8 else np.uint16)
            itemsize = dtype.itemsize

            # Read strip layout for direct-RGB mmap hint & parallel compressed strip bytes
            off_entry, cnt_entry = tags.get(273), tags.get(279)
            if off_entry is None or cnt_entry is None:
                return None
            offsets = _tiff_read_values(stream, endian, *off_entry, file_size)
            counts = _tiff_read_values(stream, endian, *cnt_entry, file_size)
            if not isinstance(offsets, tuple) or not isinstance(counts, tuple) or len(offsets) != len(counts) or not offsets:
                return None
            rows_per_strip = get_int(278, raw_h)
            if not rows_per_strip or rows_per_strip < 1:
                return None

            strip_bytes = 0
            if orientation == 1 and photometric in (1, 2) and compression in (5, 8, 32946, 32773):
                strips = (raw_h + rows_per_strip - 1) // rows_per_strip
                if (raw_h * raw_w >= _PARALLEL_STRIP_MIN_PIXELS
                        and _within_opencv_decode_limits(raw_w, raw_h)
                        and strips >= 4 and len(offsets) == strips
                        and all(o > 0 and c > 0 and o + c <= file_size for o, c in zip(offsets, counts))):
                    strip_bytes = int(sum(counts))

            predictor = get_int(317, 1)
            direct_hint = None
            if (orientation == 1 and compression == 1 and predictor == 1
                    and photometric == 2 and samples == 3
                    and (bps == 8 or endian == _NATIVE_ENDIAN)):
                expected_bytes = raw_h * raw_w * 3 * itemsize
                first_off = int(offsets[0])
                if (first_off > 0 and first_off + expected_bytes <= file_size
                        and sum(counts) == expected_bytes
                        and all(offsets[i] + counts[i] == offsets[i + 1] for i in range(len(offsets) - 1))):
                    gen = _file_generation(stream)
                    if gen is not None:
                        direct_hint = (first_off, gen)

            # ICC profile (tag 34675)
            icc_raw = b""
            if (metadata_out is not None or profiles_out is not None) and (icc_entry := tags.get(34675)) is not None:
                val = _tiff_read_values(stream, endian, *icc_entry, file_size)
                if not isinstance(val, bytes):
                    return None
                icc_raw = val

            # Pixel size calibration (tags 270, 282, 296)
            px_um = None
            has_px = px_size_out is not None
            if has_px:
                desc = ""
                if (d_entry := tags.get(270)) is not None:
                    d_val = _tiff_read_values(stream, endian, *d_entry, file_size)
                    if isinstance(d_val, str):
                        desc = d_val
                xres = None
                if (x_entry := tags.get(282)) is not None:
                    x_val = _tiff_read_values(stream, endian, *x_entry, file_size)
                    if isinstance(x_val, tuple) and x_val:
                        xres = _rational(x_val[0])
                resunit = get_int(296, 2)
                if resunit is None:
                    resunit = 2
                px_um = _calibration_from_tags(desc, xres, resunit)

            st2 = os.fstat(stream.fileno())
            if (st2.st_size, st2.st_mtime_ns) != stamp:
                raise OSError(f"Source changed while reading its preview: {path}")
    except _HEADER_PARSE_ERRORS:
        return None

    profile = _display_profile(path, icc_raw, False) if (metadata_out is not None or profiles_out is not None) else b""
    if has_px:
        px_size_out.append(px_um)
    if metadata_out is not None or profiles_out is not None:
        _record_scan_metadata(metadata_out, profiles_out, exif_bytes, profile)

    w, h = _orient_dims(raw_w, raw_h, orientation)
    _check_preview_cancel(should_cancel)
    frame = _make_source_frame(
        path, 0, h, w, 3, dtype, None, stamp, scale, orientation,
        grayscale=(photometric in (0, 1) and samples == 1),
        _tiff_strip_bytes=strip_bytes,
        _direct_tiff_hint=direct_hint,
    )
    return [frame], stamp


def _native_dng_tiff(path: str):
    """Run the C++ IFD0 DNGVersion check over an open source descriptor."""
    module = _native_header_module()
    if module is None:
        return _NATIVE_UNAVAILABLE
    try:
        with open(path, "rb") as stream:
            st = os.fstat(stream.fileno())
            return module.of_fast_is_dng_tiff(stream.fileno(), st.st_size)
    except OSError:
        return False
    except (TypeError, ValueError, RuntimeError, OverflowError, IndexError):
        return _NATIVE_UNAVAILABLE


def _fast_is_dng_tiff_python(path: str):
    try:
        with open(path, "rb") as stream:
            hdr = stream.read(8)
            if len(hdr) < 8:
                return False
            order = hdr[:2]
            if order == b"II":
                endian = "<"
            elif order == b"MM":
                endian = ">"
            else:
                return False
            if struct.unpack_from(f"{endian}H", hdr, 2)[0] != 42:
                return None
            ifd_off = struct.unpack_from(f"{endian}I", hdr, 4)[0]
            if ifd_off < 8:
                return False
            stream.seek(ifd_off)
            cnt_raw = stream.read(2)
            if len(cnt_raw) < 2:
                return False
            n_entries = struct.unpack(f"{endian}H", cnt_raw)[0]
            if n_entries == 0 or n_entries > 256:
                return None
            entries = stream.read(n_entries * 12)
            if len(entries) < n_entries * 12:
                return False
            for i in range(n_entries):
                tag = struct.unpack_from(f"{endian}H", entries, i * 12)[0]
                if tag == 50706:
                    return True
            return False
    except OSError:
        return False


def fast_is_dng_tiff(path: str):
    """Fast IFD0 check for DNGVersion (tag 50706) on classic TIFFs.

    Returns ``True`` / ``False`` when definitively determined, or ``None`` to
    fall back to ``tifffile`` (e.g., BigTIFF, SubIFDs, or malformed headers).
    """
    native = _native_dng_tiff(path)
    if native is not _NATIVE_UNAVAILABLE:
        return native
    return _fast_is_dng_tiff_python(path)


_PNG_IEND_CHUNK = b"\x00\x00\x00\x00IEND\xae\x42\x60\x82"
_PNG_TAIL_SCAN_BYTES = 8192


def _find_png_tail_exif(stream, file_size: int, idat_next_off: int, buf: bytes, buf_start: int) -> bytes | None:
    """Detect a CRC- and chunk-chain-verified post-IDAT ``eXIf`` chunk in O(1) I/O."""
    if idat_next_off >= file_size - 12:
        return None
    tail_start = max(idat_next_off, file_size - _PNG_TAIL_SCAN_BYTES)
    if buf_start <= tail_start and file_size <= buf_start + len(buf):
        tail = buf[tail_start - buf_start:file_size - buf_start]
    else:
        stream.seek(tail_start)
        tail = stream.read(file_size - tail_start)
    if len(tail) < 12 or not tail.endswith(_PNG_IEND_CHUNK):
        return None
    end_limit = len(tail) - 12
    search_end = end_limit
    while search_end >= 8:
        idx = tail.rfind(b"eXIf", 4, search_end)
        if idx < 4:
            return None
        chunk_len = struct.unpack_from(">I", tail, idx - 4)[0]
        payload_start = idx + 4
        payload_end = payload_start + chunk_len
        if payload_end + 4 <= end_limit:
            payload = tail[payload_start:payload_end]
            crc = struct.unpack_from(">I", tail, payload_end)[0]
            if zlib.crc32(payload, zlib.crc32(b"eXIf")) == crc:
                pos = payload_end + 4
                while pos < end_limit and pos + 8 <= end_limit:
                    nxt_len = struct.unpack_from(">I", tail, pos)[0]
                    pos += 12 + nxt_len
                if pos == end_limit:
                    return payload
        search_end = idx
    return None


def _decompress_png_iccp(chunk_data: bytes) -> bytes | None:
    """Validate and inflate an ``iCCP`` chunk payload, returning ``None`` on fallback."""
    nul = chunk_data.find(b"\x00")
    if nul < 0 or nul + 2 > len(chunk_data) or chunk_data[nul + 1] != 0:
        return None
    decomp = zlib.decompressobj()
    try:
        icc_raw = decomp.decompress(chunk_data[nul + 2:], 4 * 1024 * 1024 + 1)
    except zlib.error:
        return None
    if decomp.unconsumed_tail or not decomp.eof or len(icc_raw) > 4 * 1024 * 1024:
        return None
    return icc_raw


def _native_png_scan(path: str, metadata_out, profiles_out):
    """Run the C++ PNG header scan over the already-open source descriptor."""
    module = _native_header_module()
    if module is None:
        return _NATIVE_UNAVAILABLE
    try:
        with open(path, "rb") as stream:
            st = os.fstat(stream.fileno())
            file_size = st.st_size
            stamp = (file_size, st.st_mtime_ns)
            result = module.of_fast_scan_png_header(
                stream.fileno(), file_size, metadata_out is not None,
                metadata_out is not None or profiles_out is not None,
            )
            if result is None:
                return None
            (raw_w, raw_h, bit_depth, color_type, orientation, has_exif, exif_payload,
             has_icc, icc_chunk) = result
            st2 = os.fstat(stream.fileno())
            if (st2.st_size, st2.st_mtime_ns) != stamp:
                raise OSError(f"Source changed while reading its preview: {path}")
    except OSError:
        raise
    except (TypeError, ValueError, RuntimeError, OverflowError, IndexError):
        return _NATIVE_UNAVAILABLE
    return (
        stamp, raw_w, raw_h, bit_depth, color_type, orientation,
        has_exif, bytes(exif_payload), has_icc, bytes(icc_chunk),
    )


def _complete_png_scan(path, raw_w, raw_h, bit_depth, color_type, orientation, stamp, scale,
                       should_cancel, metadata_out, profiles_out, exif_payload, icc_chunk):
    from core.image_loader import _display_profile
    from core.source_frames import (
        _check_preview_cancel, _make_source_frame, _orient_dims, _record_scan_metadata,
    )
    icc_raw = b""
    if icc_chunk is not None:
        icc_raw = _decompress_png_iccp(icc_chunk)
        if icc_raw is None:
            return None
    exif_bytes = b""
    if metadata_out is not None and exif_payload is not None:
        parsed_exif = _sanitize_exif_payload(path, exif_payload)
        if parsed_exif is None:
            return None
        exif_bytes = parsed_exif
    profile = _display_profile(path, icc_raw, False) if (metadata_out is not None or profiles_out is not None) else b""
    if metadata_out is not None:
        _record_scan_metadata(metadata_out, profiles_out, exif_bytes, profile)
    elif profiles_out is not None:
        profiles_out.append(profile)

    width, height = _orient_dims(raw_w, raw_h, orientation)
    _check_preview_cancel(should_cancel)
    frame = _make_source_frame(
        path, 0, height, width, 3, np.dtype(np.uint8 if bit_depth == 8 else np.uint16), None, stamp, scale, orientation,
        grayscale=(color_type == 0),
    )
    return [frame], stamp


def fast_scan_png_header(path: str, scale: float, should_cancel, metadata_out, profiles_out):
    """Single-open header scan for opaque 8/16-bit grayscale or RGB PNGs.

    Returns ``(frames, stamp)`` or ``None`` to fall back to Pillow for alpha,
    palette, ``tRNS``, APNG, exotic bit depths, or malformed headers.
    """
    from core.source_frames import _check_preview_cancel
    _check_preview_cancel(should_cancel)
    native = _native_png_scan(path, metadata_out, profiles_out)
    if native is not _NATIVE_UNAVAILABLE:
        if native is None:
            return _scan_png_header_python(path, scale, should_cancel, metadata_out, profiles_out)
        (stamp, raw_w, raw_h, bit_depth, color_type, orientation,
         has_exif, exif_payload, has_icc, icc_chunk) = native
        return _complete_png_scan(
            path, raw_w, raw_h, bit_depth, color_type, orientation, stamp, scale,
            should_cancel, metadata_out, profiles_out,
            exif_payload if has_exif else None,
            icc_chunk if has_icc else None,
        )
    return _scan_png_header_python(path, scale, should_cancel, metadata_out, profiles_out)


def _scan_png_header_python(path: str, scale: float, should_cancel, metadata_out, profiles_out):
    """Pure-Python PNG header scan fallback (used when native is absent or unsupported)."""
    from core.image_loader import _EXIF_SNAPSHOT_LIMIT, _display_profile
    from core.source_frames import (
        _check_preview_cancel, _make_source_frame, _orient_dims, _record_scan_metadata,
    )
    from utils.image_utils import SourceExifTooLarge

    _check_preview_cancel(should_cancel)
    orientation = 1
    exif_payload = None
    exif_oversize = 0
    icc_raw = b""
    try:
        with open(path, "rb") as stream:
            st = os.fstat(stream.fileno())
            file_size = st.st_size
            stamp = (file_size, st.st_mtime_ns)
            buf = stream.read(8192)
            if len(buf) < 33 or buf[:8] != b"\x89PNG\r\n\x1a\n":
                return None
            if struct.unpack_from(">I", buf, 8)[0] != 13 or buf[12:16] != b"IHDR":
                return None
            raw_w, raw_h, bit_depth, color_type, comp, flt_m, interlace = struct.unpack_from(">IIBBBBB", buf, 16)
            if (raw_w <= 0 or raw_h <= 0 or bit_depth not in (8, 16) or color_type not in (0, 2)
                    or comp != 0 or flt_m != 0 or interlace not in (0, 1)):
                return None

            buf_start, file_off, saw_idat, idat_next_off = 0, 33, False, 0

            def _read_exact(offset: int, length: int) -> bytes | None:
                rel = offset - buf_start
                if 0 <= rel and rel + length <= len(buf):
                    return buf[rel:rel + length]
                stream.seek(offset)
                data = stream.read(length)
                return data if len(data) == length else None

            while file_off + 8 <= file_size:
                hdr = _read_exact(file_off, 8)
                if hdr is None:
                    return None
                length, ctype = struct.unpack(">I4s", hdr)
                data_off = file_off + 8
                next_off = data_off + length + 4
                if next_off > file_size:
                    return None
                if ctype == b"IDAT":
                    saw_idat, idat_next_off = True, next_off
                    break
                if ctype in (b"tRNS", b"acTL", b"IEND"):
                    return None
                if ctype == b"eXIf":
                    if length > _EXIF_SNAPSHOT_LIMIT:
                        exif_oversize = length
                        break
                    raw_exif = _read_exact(data_off, length)
                    if raw_exif is None:
                        return None
                    prefixed = b"Exif\x00\x00" + raw_exif
                    orientation = _parse_exif_orientation(prefixed)
                    if metadata_out is not None and exif_payload is None:
                        exif_payload = prefixed
                elif ctype == b"iCCP" and (metadata_out is not None or profiles_out is not None):
                    if length > 4 * 1024 * 1024:
                        return None
                    chunk_data = _read_exact(data_off, length)
                    if chunk_data is None:
                        return None
                    icc_raw = _decompress_png_iccp(chunk_data)
                    if icc_raw is None:
                        return None
                file_off = next_off
                if file_off - buf_start >= len(buf) and file_off < file_size:
                    stream.seek(file_off)
                    buf_start = file_off
                    buf = stream.read(8192)

            if exif_oversize:
                if metadata_out is not None:
                    raise SourceExifTooLarge(path, exif_oversize, _EXIF_SNAPSHOT_LIMIT)
                return None
            if not saw_idat:
                return None
            if exif_payload is None and orientation == 1:
                _check_preview_cancel(should_cancel)
                tail_exif = _find_png_tail_exif(stream, file_size, idat_next_off, buf, buf_start)
                if tail_exif is not None:
                    prefixed = b"Exif\x00\x00" + tail_exif
                    orientation = _parse_exif_orientation(prefixed)
                    if metadata_out is not None:
                        exif_payload = prefixed
            st2 = os.fstat(stream.fileno())
            if (st2.st_size, st2.st_mtime_ns) != stamp:
                raise OSError(f"Source changed while reading its preview: {path}")
    except SourceExifTooLarge:
        raise
    except _HEADER_PARSE_ERRORS:
        return None

    exif_bytes = b""
    if metadata_out is not None and exif_payload is not None:
        parsed_exif = _sanitize_exif_payload(path, exif_payload)
        if parsed_exif is None:
            return None
        exif_bytes = parsed_exif
    profile = _display_profile(path, icc_raw, False) if (metadata_out is not None or profiles_out is not None) else b""
    if metadata_out is not None:
        _record_scan_metadata(metadata_out, profiles_out, exif_bytes, profile)
    elif profiles_out is not None:
        profiles_out.append(profile)

    width, height = _orient_dims(raw_w, raw_h, orientation)
    _check_preview_cancel(should_cancel)
    frame = _make_source_frame(
        path, 0, height, width, 3, np.dtype(np.uint8 if bit_depth == 8 else np.uint16), None, stamp, scale, orientation,
        grayscale=(color_type == 0),
    )
    return [frame], stamp


def try_fast_scan_header(path: str, extension: str, scale: float, page_index, should_cancel,
                         metadata_out, px_size_out, profiles_out):
    """Dispatch single-open binary header scan for baseline JPEG, opaque PNG, or classic TIFF."""
    from core.image_loader import _JPEG_EXTENSIONS
    if extension == ".png":
        return fast_scan_png_header(path, scale, should_cancel, metadata_out, profiles_out)
    if extension in _JPEG_EXTENSIONS:
        return fast_scan_jpeg_header(path, scale, should_cancel, metadata_out, profiles_out)
    if extension in TIFF_EXTENSIONS and page_index is None:
        return fast_scan_tiff_header(path, scale, should_cancel, metadata_out, px_size_out, profiles_out)
    return None


def tiff_direct_hint_from_page(tif, page, orientation: int, scale: float):
    """Extract ``(offset, generation)`` direct-RGB hint from an already-opened ``tifffile`` page."""
    if not (orientation == 1 and scale == 1.0 and page.is_memmappable and int(page.photometric) == 2
            and page.axes == "YXS" and page.samplesperpixel == 3
            and np.dtype(page.dtype) in (np.uint8, np.uint16)
            and np.dtype(page.dtype).newbyteorder(tif.byteorder).isnative
            and page.bitspersample == np.dtype(page.dtype).itemsize * 8 and page.dataoffsets):
        return None
    fh = getattr(tif.filehandle, "_fh", tif.filehandle)
    if not hasattr(fh, "fileno"):
        return None
    from core.source_frames import _file_generation
    try:
        gen = _file_generation(fh)
    except OSError:
        return None
    return (int(page.dataoffsets[0]), gen) if gen is not None else None


def _direct_tiff_mmap_spec(frame):
    """Return ``(dtype, offset, expected_gen, is_mapped)`` for an unmodified direct RGB TIFF, else ``None``."""
    from core.source_frames import SourceFrame
    if (type(frame) is not SourceFrame or frame.transforms or frame.scale != 1.0
            or frame.orientation != 1 or frame.ndim != 3 or frame.shape[2] != 3):
        return None
    dtype = np.dtype(frame.dtype)
    if dtype not in (np.uint8, np.uint16):
        return None
    if frame._rgb_tiff_offset is not None and frame._rgb_tiff_generation is not None:
        return dtype, frame._rgb_tiff_offset, frame._rgb_tiff_generation, True
    if frame._direct_tiff_hint is not None and frame.linear_metadata is None:
        offset, expected_gen = frame._direct_tiff_hint
        return dtype, offset, expected_gen, False
    return None


def direct_rgb_tiff_gray16(frame, *, roi=None, depth_color=False, should_cancel=None, digest_out=None):
    """Zero-copy mmap RGB->gray16 for direct uncompressed RGB TIFFs (alignment & OpenFocus B depth).

    Both alignment ``(R+G+B)//3`` and depth ``((R+G+B)*scale*85)>>8`` are channel-order
    symmetric, so reading directly from the RGB mmap eliminates the full-frame BGR
    allocation, channel swap, and ``tifffile`` reopen while remaining 0-LSB bit-exact.
    """
    from core.source_frames import _check_resolution_cancel, _file_generation
    _check_resolution_cancel(should_cancel)
    spec = _direct_tiff_mmap_spec(frame)
    if spec is None:
        return None
    dtype, offset, expected_gen, is_mapped = spec
    with open(frame.path, "rb") as stream:
        if _file_generation(stream) != expected_gen:
            if is_mapped:
                raise OSError(f"Source changed since it was opened; reopen the stack: {frame.path}")
            return None
        with mmap.mmap(stream.fileno(), 0, access=mmap.ACCESS_READ) as mm:
            if digest_out is not None:
                import hashlib
                digest = hashlib.sha256()
                view = memoryview(mm)
                total = len(view)
                for pos in range(0, total, 65536):
                    _check_resolution_cancel(should_cancel)
                    digest.update(view[pos:pos + 65536])
                del view
                digest_out.append(digest.hexdigest())
            rgb_full = np.ndarray(frame.shape, dtype=dtype, buffer=mm, offset=offset)
            try:
                region = rgb_full[roi[1]:roi[1] + roi[3], roi[0]:roi[0] + roi[2]] if roi is not None else rgb_full
                if depth_color:
                    from fusion_methods._openfocus_execution import run_bands
                    from fusion_methods._openfocus_kernels import gray_rows
                    gray = np.empty(region.shape[:2], dtype=np.uint16)
                    scale = 256 if dtype == np.uint8 else 1
                    run_bands(gray.shape[0], 128, lambda s, e, _r=region, _g=gray, _sc=scale: (
                        _check_resolution_cancel(should_cancel), gray_rows(_r, _g, s, e, _sc, True)))
                else:
                    from core import _alignment_kernels as _native_kernels
                    from core.openfocus_alignment import _run_row_bands
                    gray = np.empty(region.shape[:2], dtype=np.uint16)
                    if _native_kernels.available():
                        kernel_rows = _native_kernels.gray16_u8_rows if dtype == np.uint8 else _native_kernels.gray16_u16_rows
                        _run_row_bands(len(region), 128, should_cancel, kernel_rows, region, gray,
                                       parallel_pixels=region.shape[0] * region.shape[1])
                    else:
                        for y, row in enumerate(region):
                            _check_resolution_cancel(should_cancel)
                            gray[y] = row[:, :3].sum(axis=1, dtype=np.uint32) // 3
                            if dtype == np.uint8:
                                gray[y] <<= 8
                del region
            finally:
                del rgb_full
        if _file_generation(stream) != expected_gen:
            raise OSError(f"Source changed since it was opened; reopen the stack: {frame.path}")
    _check_resolution_cancel(should_cancel)
    return gray


def open_direct_rgb_tiff_mmap(frame):
    """Return ``(rgb_ndarray, closer)`` mmap view for a direct RGB TIFF, or ``None``."""
    from core.source_frames import _file_generation
    spec = _direct_tiff_mmap_spec(frame)
    if spec is None:
        return None
    dtype, offset, expected_gen, is_mapped = spec
    stream = open(frame.path, "rb")
    mm = None
    try:
        if _file_generation(stream) != expected_gen:
            stream.close()
            if is_mapped:
                raise OSError(f"Source changed since it was opened; reopen the stack: {frame.path}")
            return None
        mm = mmap.mmap(stream.fileno(), 0, access=mmap.ACCESS_READ)
        arr = np.ndarray(frame.shape, dtype=dtype, buffer=mm, offset=offset)
    except BaseException:
        if mm is not None:
            mm.close()
        stream.close()
        raise

    def closer():
        nonlocal arr
        arr = None
        changed = False
        try:
            mm.close()
            if sys.exc_info()[0] is None and _file_generation(stream) != expected_gen:
                changed = True
        finally:
            stream.close()
        if changed:
            raise OSError(f"Source changed since it was opened; reopen the stack: {frame.path}")

    return arr, closer


def map_direct_tiff_frame(frame, is_linear_dng: bool):
    """Attach direct-RGB mmap offset/generation to ``frame`` using header hint or TIFF probe."""
    from dataclasses import replace
    from core.source_frames import _file_generation_at, _open_verified_tiff_stream
    if not is_linear_dng and frame._direct_tiff_hint is not None:
        offset, gen = frame._direct_tiff_hint
        if _file_generation_at(frame.path) == gen:
            return replace(frame, _rgb_tiff_offset=offset, _rgb_tiff_generation=gen)
    with _open_verified_tiff_stream(frame, linear_dng=is_linear_dng) as (_, generation, info):
        if generation is not None and info is not None:
            offset = info.dataoffsets[0] if is_linear_dng else info
            return replace(frame, _rgb_tiff_offset=offset, _rgb_tiff_generation=generation)
    return frame


def map_native_rgb_tiffs(frames, should_cancel=None):
    """Map eligible uncompressed native-endian RGB TIFF/linear-DNG frames for zero-copy mmap."""
    from dataclasses import replace
    from functools import partial
    from core.registration import PerspectiveWarp
    from core.source_frames import (
        FusionColorTransform, ProcessedFrame, SourceFrame, _ExposureGain,
        _check_resolution_cancel, _crop_pixels, _match_alignment_processor,
    )
    result = []
    for frame in frames:
        _check_resolution_cancel(should_cancel)
        if type(frame) is ProcessedFrame:
            proc = frame.processor
            wrappable = (
                isinstance(proc, (FusionColorTransform, _ExposureGain, PerspectiveWarp))
                or _match_alignment_processor(proc) is not None
                or (isinstance(proc, partial) and proc.func is _crop_pixels)
            )
            if wrappable:
                source, = map_native_rgb_tiffs((frame.source,), should_cancel)
                if source is not frame.source:
                    frame = replace(frame, source=source)
                result.append(frame)
                continue
        if isinstance(frame, SourceFrame) and frame.scale == 1 and not frame.transforms and frame.orientation == 1:
            ext = os.path.splitext(frame.path)[1].lower()
            is_tiff_rgb = not frame.raw_sensor_shape and frame.linear_metadata is None and ext in TIFF_EXTENSIONS
            is_dng_u16 = frame.linear_metadata is not None and frame.dtype == np.dtype(np.uint16) and ext in (".dng", *TIFF_EXTENSIONS)
            if is_tiff_rgb or is_dng_u16:
                frame = map_direct_tiff_frame(frame, is_dng_u16)
        result.append(frame)
    return result
