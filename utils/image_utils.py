from __future__ import annotations
import math
import mmap
import numbers
import os
import struct
import threading
import zlib
from collections import deque
from concurrent.futures import ThreadPoolExecutor, wait
from functools import lru_cache
from typing import TYPE_CHECKING, Iterable, Optional

from utils.file_modes import atomic_temp_write
from utils.logging_setup import get_logger

if TYPE_CHECKING: from PyQt6.QtGui import QPixmap

class _Deferred:  # module stand-in importing its module on first attribute use
    def __init__(self, name): self._name, self._module = name, None
    def __getattr__(self, item):
        self._module = self._module or __import__(self._name, fromlist=[item])
        return getattr(self._module, item)

np, cv2, _export_guards = _Deferred("numpy"), _Deferred("cv2"), _Deferred("utils._export_guards")


def _as_bgr(img: np.ndarray) -> np.ndarray:
    if img.ndim == 2:
        return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    return img[:, :, :3] if img.shape[2] == 4 else img


def _parse_options(params) -> dict:
    return dict(zip((params or [])[::2], (params or [])[1::2]))


def _rgb_code(samples: int) -> int:
    return cv2.COLOR_BGRA2RGBA if samples == 4 else cv2.COLOR_BGR2RGB


def _is_bgr_rev(img: np.ndarray) -> bool:
    return (img.ndim == 3 and img.shape[2] == 3
            and not img.flags.c_contiguous and img[..., ::-1].flags.c_contiguous)


def _ndarray_view(arr: np.ndarray) -> np.ndarray:
    return arr if type(arr) is np.ndarray else arr.view(np.ndarray)


def _2d_view(arr: np.ndarray) -> np.ndarray:
    return arr if arr.ndim == 2 else arr.reshape(arr.shape[0], -1)


def _to_pil_image(image: np.ndarray):
    from PIL import Image
    if image.ndim == 3 and image.shape[2] == 3 and image.dtype == np.uint8 and image.flags.c_contiguous:
        return Image.frombuffer('RGB', (image.shape[1], image.shape[0]), cv2.cvtColor(image, cv2.COLOR_BGR2RGB), 'raw', 'RGB', 0, 1)
    return Image.fromarray(cv2.cvtColor(image, _rgb_code(image.shape[2])) if image.ndim == 3 else image)


def _pil_feature(name: str) -> bool:
    try:
        from PIL import features
        return bool(features.check(name))
    except Exception:
        get_logger(__name__).debug(f"PIL feature check failed: {name}", exc_info=True)
        return False


@lru_cache(maxsize=1)
def srgb_icc_profile() -> bytes:
    """Return an ICC profile for pixels developed into sRGB."""
    from PIL import ImageCms
    return ImageCms.ImageCmsProfile(ImageCms.createProfile('sRGB')).tobytes()


def imread_unicode(path, flags: int = -1):  # -1 is cv2.IMREAD_UNCHANGED; keeps the cv2 import lazy
    """Read an image file safely across non-ASCII Windows paths."""
    path_str = os.fspath(path)
    if os.name != "nt" or path_str.isascii():
        return cv2.imread(path_str, flags)
    try:
        data = np.fromfile(path_str, dtype=np.uint8)
    except OSError:
        return None
    return cv2.imdecode(data, flags) if data.size else None


def pixmap_to_cv2(pixmap) -> Optional[np.ndarray]:
    try:
        from PyQt6.QtGui import QImage
        qimage = pixmap.toImage().convertToFormat(QImage.Format.Format_RGBA8888)
        w, h = qimage.width(), qimage.height()
        ptr = qimage.bits()
        ptr.setsize(qimage.bytesPerLine() * h)
        return cv2.cvtColor(np.frombuffer(ptr, np.uint8).reshape((h, w, 4)), cv2.COLOR_RGBA2BGR)
    except Exception:
        get_logger(__name__).debug("QPixmap to NumPy conversion failed", exc_info=True)
        return None


def composite_transparent_for_display(image: np.ndarray, *, origin=(0, 0), scale=(1, 1), alpha=None) -> np.ndarray:
    """Composite straight-alpha pixels, optionally supplied as a separate plane."""
    image = to_display_uint8(image)
    if alpha is None:
        if image.ndim != 3 or image.shape[2] != 4:
            return image
    else:
        if image.ndim != 3 or image.shape[2] != 3 or np.shape(alpha) != image.shape[:2]:
            raise ValueError('Separate alpha must match the BGR image dimensions')
        alpha = to_display_uint8(alpha)
    h, w = image.shape[:2]
    rows = (np.floor((origin[1] + np.arange(h) * scale[1]) / 12).astype(np.int64) & 1).astype(np.uint16)
    cols = (np.floor((origin[0] + np.arange(w) * scale[0]) / 12).astype(np.int64) & 1).astype(np.uint16)
    alpha = image[..., 3] if alpha is None else alpha
    out = np.empty((h, w, 3), dtype=np.uint8)
    for top in range(0, h, 128):
        band = slice(top, top + 128)
        coverage = alpha[band].astype(np.uint16)
        background = ((rows[band, None] ^ cols) * 48 + 160) * (255 - coverage) + 127
        values = np.empty_like(background)
        for channel in range(3):
            np.multiply(image[band, :, channel], coverage, out=values)
            values += background
            values //= 255
            out[band, :, channel] = values
    return out


def cv2_to_pixmap(
    cv2_img: np.ndarray, *, icc_profile: bytes = b"", apply_icc: bool = True, display_profile: bytes = b"",
) -> 'QPixmap':
    """Make a raster pixmap, optionally rendering directly to the monitor ICC space."""
    from PyQt6.QtGui import QImage, QPixmap
    try:
        if apply_icc and (icc_profile or display_profile):
            from core.color_management import convert_bgr_for_display, _qimage_for_display_pixels
            converted = convert_bgr_for_display(cv2_img, icc_profile, display_profile)
            qimage = _qimage_for_display_pixels(converted) if converted is not cv2_img else None
            cv2_img = converted
            if qimage is not None:
                if cv2_img.shape[2] == 4:
                    for top in range(0, len(cv2_img), 128):
                        band = cv2_img[top:top + 128]
                        band[..., :3] = composite_transparent_for_display(band, origin=(0, top))
                        band[..., 3] = 255
                    qimage.reinterpretAsFormat(QImage.Format.Format_RGB32)
                return QPixmap.fromImage(qimage)
        if cv2_img.dtype != np.uint8:
            cv2_img = to_display_uint8(cv2_img)
        if cv2_img.ndim == 3 and cv2_img.shape[2] == 4:
            cv2_img = composite_transparent_for_display(cv2_img)
        if cv2_img.ndim == 3 and cv2_img.shape[2] == 3:
            bgr = np.ascontiguousarray(cv2_img)
            h, w = bgr.shape[:2]
            qimage = QImage(bgr.data, w, h, 3 * w, QImage.Format.Format_BGR888)
        else:
            gray = np.ascontiguousarray(cv2.cvtColor(cv2_img, cv2.COLOR_BGR2GRAY) if cv2_img.ndim == 3 else cv2_img)
            h, w = gray.shape[:2]
            qimage = QImage(gray.data, w, h, w, QImage.Format.Format_Grayscale8)
        return QPixmap.fromImage(qimage)
    except Exception:
        get_logger(__name__).debug("Pixmap rasterization failed", exc_info=True)
        return QPixmap()


def get_imwrite_params(extension: str) -> list:
    """Get OpenCV imwrite parameters for maximum quality based on file extension."""
    ext = extension.lower()
    if ext in (".jpg", ".jpeg", ".jpe", ".jfif"):
        return [cv2.IMWRITE_JPEG_QUALITY, 100]
    table = {
        ".webp": [cv2.IMWRITE_WEBP_QUALITY, 101], ".png": [cv2.IMWRITE_PNG_COMPRESSION, 0],
        ".tif": [cv2.IMWRITE_TIFF_COMPRESSION, 1], ".tiff": [cv2.IMWRITE_TIFF_COMPRESSION, 1],
    }
    if ext in table:
        return table[ext]
    if ext == ".jp2" and (flag := getattr(cv2, "IMWRITE_JPEG2000_COMPRESSION_X1000", None)) is not None:
        return [flag, 1000]
    return []


def thumbnail_bgr(img: np.ndarray, size: int) -> np.ndarray:
    """Downscale first, then convert to display BGR."""
    if img is None or getattr(img, "size", 0) == 0:
        return np.zeros((1, 1, 3), np.uint8)
    if img.ndim == 3 and img.shape[2] == 4:
        img = composite_transparent_for_display(img)
    h, w = img.shape[:2]
    target = max(1, int(size))
    scale = min(target / float(max(1, w)), target / float(max(1, h)), 1.0)
    if scale < 1.0:
        img = cv2.resize(img, (max(1, int(round(w * scale))), max(1, int(round(h * scale)))),
                         interpolation=cv2.INTER_AREA)
    display = to_display_uint8(img)
    return cv2.cvtColor(display, cv2.COLOR_GRAY2BGR) if display.ndim == 2 else display


_IMAGE_KERNELS = None
_IMAGE_KERNELS_LOCK = threading.Lock()
_IMAGE_KERNEL_STARTUP_BYTES = 64 * 1024 * 1024


def _load_image_kernels():
    """Lazily admit and import native image kernels, keeping pure fallback intact."""
    global _IMAGE_KERNELS
    if _IMAGE_KERNELS is not None:
        return _IMAGE_KERNELS or None
    with _IMAGE_KERNELS_LOCK:
        if _IMAGE_KERNELS is not None:
            return _IMAGE_KERNELS or None
        try:
            from core.resource_policy import ResourceLimitError, require_memory
            require_memory(_IMAGE_KERNEL_STARTUP_BYTES)
        except (ImportError, ResourceLimitError):
            return None
        try:
            from utils import _image_kernels
        except (ImportError, OSError, RuntimeError):
            _IMAGE_KERNELS = False
        else:
            _IMAGE_KERNELS = _image_kernels if _image_kernels._JIT_ENABLED else False
        return _IMAGE_KERNELS or None


def to_display_uint8(img: np.ndarray) -> np.ndarray:
    """Convert any supported bit depth to uint8 for on-screen display."""
    if img.dtype == np.uint16:
        if img.ndim in (2, 3) and img.size >= 262144 and img.flags.aligned:
            from core._native import load_native as _get_native
            native_mod = _get_native()
            bgr_rev = _is_bgr_rev(img)
            if native_mod is not None and hasattr(native_mod, "of_u16_to_display_u8"):
                out = np.empty(img.shape, dtype=np.uint8)
                try:
                    from utils.platform_utils import cpu_limits
                    threads = max(1, min(8, int(cpu_limits()[0] or 4)))
                except Exception:
                    threads = 4
                native_mod.of_u16_to_display_u8(img[..., ::-1] if bgr_rev else img, out, bgr_rev, threads)
                return out
            if (kernels := _load_image_kernels()) is not None:
                height = img.shape[0]
                out = np.empty(img.shape, dtype=np.uint8)
                workers = kernels.worker_count(img.size, height, 128, 4)
                if img.ndim == 2 or img.flags.c_contiguous:
                    fn, src, dst = kernels.u16_to_display_u8_2d, _2d_view(img), _2d_view(out)
                elif bgr_rev:
                    fn, src, dst = kernels.u16_bgr_rev_to_display_u8, img[..., ::-1], out
                else:
                    fn, src, dst = kernels.u16_to_display_u8_3d, img, out
                if kernels.run_image_bands(height, 128, fn, src, dst, workers=workers) is not None:
                    return out
                del dst, out
        return cv2.convertScaleAbs(img, alpha=1.0 / 257.0).reshape(img.shape)
    if img.dtype.kind == "f":
        if not img.ndim:
            return (np.clip(img, 0.0, 1.0) * 255.0).round().astype(np.uint8)
        out = np.empty_like(img, dtype=np.uint8, subok=False)
        if img.size:
            block = min(img.size, (256 * 1024) // img.dtype.itemsize)
            scratch = np.empty(block, dtype=img.dtype.newbyteorder('='))
            with np.nditer((img, out), flags=['external_loop', 'buffered'],
                           op_flags=[['readonly'], ['writeonly']], buffersize=block) as bands:
                for source, target in bands:
                    values = scratch[:source.size]
                    np.clip(source, 0.0, 1.0, out=values)
                    np.multiply(values, 255.0, out=values)
                    np.rint(values, out=values)
                    np.copyto(target, values, casting='unsafe')
        return out
    return img if img.dtype == np.uint8 else img.astype(np.uint8)


def imwrite_multi_tiff(path: str, images, *, icc_profile: bytes = b"", page_specs=None) -> bool:
    """Atomically write a lazy stack with the shared bounded TIFF page writer."""
    return imwrite_auto(path, pages=images, params=[cv2.IMWRITE_TIFF_COMPRESSION, 1 if icc_profile else 5],
                        exif=b'', icc_profile=icc_profile, page_specs=page_specs)


def to_normalized_float32(image: np.ndarray) -> np.ndarray:
    """Convert uint8/uint16/float pixels to normalized float32 in [0.0, 1.0]."""
    arr = np.asarray(image)
    if arr.dtype == np.float32:
        return arr
    if np.issubdtype(arr.dtype, np.floating):
        return arr.astype(np.float32)
    if arr.dtype in (np.uint8, np.uint16):
        return np.multiply(arr, np.float32(1.0 / (255.0 if arr.dtype == np.uint8 else 65535.0)), dtype=np.float32)
    info = np.iinfo(arr.dtype)
    return np.multiply(arr, np.float32(1.0 / float(info.max) if info.max > 0 else 1.0), dtype=np.float32)


def imwrite_float32_tiff(
    path: str, image: np.ndarray, *, exif: Optional[bytes] = None,
    icc_profile: bytes = b"", strip_exif: bool = False, should_cancel=None,
) -> bool:
    """Atomically write an image as an uncompressed 32-bit IEEE float TIFF."""
    arr = np.asarray(image)
    if arr.ndim not in (2, 3) or not arr.size or (arr.ndim == 3 and arr.shape[2] not in (3, 4)):
        return False
    return imwrite_auto(
        path, arr, get_imwrite_params(".tif"), exif=b"" if strip_exif else exif,
        icc_profile=icc_profile, strip_exif=strip_exif, stream_tiff=True,
        float32_output=True, should_cancel=should_cancel)


def jp2_codec_available() -> bool:
    """Return True when Pillow OpenJPEG or OpenCV JPEG 2000 encoding is available."""
    if _pil_feature("jpg_2000"):
        return True
    try:
        ok, buf = cv2.imencode(".jp2", np.zeros((32, 32, 3), dtype=np.uint8))
        return bool(ok and buf is not None and len(buf) > 0)
    except Exception:
        get_logger(__name__).debug("JPEG 2000 codec probe failed", exc_info=True)
        return False


def _try_cv2_jp2(handle, work: np.ndarray, params: Optional[list], should_cancel) -> bool:
    try:
        ok, encoded = cv2.imencode(".jp2", work, params or [])
    except Exception:
        get_logger(__name__).debug("JPEG 2000 strip encoding failed", exc_info=True)
        return False
    if ok and encoded is not None and len(encoded) > 0:
        _check_write_cancelled(should_cancel)
        handle.write(encoded)
        return True
    return False


# JPEG 2000 EXIF is a UUID box whose 16-byte identifier is followed by a
# TIFF stream (byte order, magic, then the IFD chain).
_JP2_EXIF_UUID = b"JpgTiffExif->JP2"


def _append_jp2_exif_box(handle, exif_tiff: bytes) -> None:
    if not exif_tiff:
        return
    handle.seek(0, os.SEEK_END)
    handle.write(struct.pack(">I", len(exif_tiff) + 24) + b"uuid" + _JP2_EXIF_UUID + exif_tiff)


def _write_jp2(handle, image: np.ndarray, params: Optional[list], profile: bytes, should_cancel,
               exif_tiff: bytes = b"") -> None:
    """Encode an image as JPEG 2000 (`.jp2`) via Pillow OpenJPEG with OpenCV fallback."""
    _check_write_cancelled(should_cancel)
    if _pil_feature("jpg_2000"):
        work = image
        if work.dtype == np.uint16 and work.ndim == 3 and min(work.shape[:2]) >= 32:
            if _try_cv2_jp2(handle, work, params, should_cancel):
                _append_jp2_exif_box(handle, exif_tiff)
                return
            work = to_display_uint8(work)
        elif work.dtype not in (np.uint8, np.uint16):
            work = to_display_uint8(work)
        pil_img = _to_pil_image(work)
        flag = getattr(cv2, "IMWRITE_JPEG2000_COMPRESSION_X1000", None)
        ratio = int(_parse_options(params).get(flag, 1000)) if flag is not None else 1000
        save_kw: dict = {"format": "JPEG2000"}
        if ratio >= 1000 or ratio <= 0:
            save_kw["irreversible"] = False
        else:
            save_kw.update(irreversible=True, quality_mode="rates",
                           quality_layers=[max(1.0, 1000.0 / float(ratio))])
        if profile:
            save_kw["icc_profile"] = profile
        try:
            pil_img.save(handle, **save_kw)
            _append_jp2_exif_box(handle, exif_tiff)
        finally:
            pil_img.close()
        return
    work = image if image.dtype in (np.uint8, np.uint16) else to_display_uint8(image)
    if not _try_cv2_jp2(handle, work, params, should_cancel):
        raise ImageWriteError("jp2_unavailable", "JPEG 2000 codec is unavailable in this environment.")
    _append_jp2_exif_box(handle, exif_tiff)


def imwrite_float_tiff(path: str, image: np.ndarray, metadata: dict, *, should_cancel=None) -> bool:
    """Write physical depth as float32 TIFF, preserving NaN and unit metadata."""
    import json
    from PIL import Image
    values = np.asarray(image, dtype=np.float32)
    if values.ndim != 2 or not values.size:
        return False
    try:
        description = Image.Exif()
        description[270] = json.dumps(metadata, ensure_ascii=True, allow_nan=False)
        return imwrite_auto(path, values, get_imwrite_params('.tif'), exif=description.tobytes(),
                            stream_tiff=True, should_cancel=should_cancel)
    except (OSError, ValueError, TypeError):
        return False


SOURCE_EXIF = b""
_PNG_EXIF_LIMIT = 16 * 1024 * 1024


class SourceExifTooLarge(OSError):
    """A source image's EXIF exceeds the loader's metadata budget."""

    def __init__(self, filename, size: int, limit: int):
        self.filename = os.fspath(filename) if filename else ""
        self.path, self.size, self.limit = self.filename, int(size), int(limit)
        self.message = (f"EXIF metadata is too large to load: {self.size} bytes "
                        f"(limit {self.limit}); remove or reduce the EXIF metadata in "
                        f"{self.filename} before loading it.")
        super().__init__(self.message)

    def __str__(self):
        return self.message


class ImageWriteError(OSError):
    """An image write failed for a metadata/layout reason with a stable code."""

    def __init__(self, code: str, detail: str = ""):
        super().__init__(detail or code)
        self.code, self.detail = str(code), str(detail)


def _exif_len(exif) -> int:
    return len(exif.tobytes()) if exif is not None else 0


def _validate_jpeg_metadata(meta, profile: bytes) -> tuple[bytes, int]:
    exif_bytes = meta.tobytes() if meta is not None else b""
    if len(exif_bytes) + 2 > 65535:
        raise ImageWriteError(
            'exif_too_large',
            f'EXIF is too large for JPEG ({len(exif_bytes)} bytes; max 65533). '
            'Use PNG/TIFF or remove the metadata.')
    segment_size = 65519
    count = (len(profile) + segment_size - 1) // segment_size if profile else 0
    if count > 255:
        raise ImageWriteError(
            'icc_too_large',
            f'ICC profile is too large for JPEG ({len(profile)} bytes; {count} segments; '
            'max 255). Use PNG/TIFF or remove the profile.')
    return exif_bytes, count


def set_source_exif(exif: bytes) -> None:
    global SOURCE_EXIF
    SOURCE_EXIF = exif or b""


def _scan_png_exif_io(read_exact, skip_bytes, filename: str = "") -> Optional[bytes]:
    if read_exact(8) != b"\x89PNG\r\n\x1a\n":
        raise OSError("Invalid PNG signature")
    while True:
        header = read_exact(8)
        if len(header) != 8:
            raise OSError("Truncated PNG metadata")
        length = int.from_bytes(header[:4], "big")
        kind = header[4:]
        if kind == b"IEND":
            return None
        if kind == b"eXIf":
            if length > _PNG_EXIF_LIMIT:
                raise SourceExifTooLarge(filename, length, _PNG_EXIF_LIMIT)
            payload = read_exact(length)
            crc = read_exact(4)
            if (len(payload) != length or len(crc) != 4
                    or zlib.crc32(payload, zlib.crc32(kind)) != int.from_bytes(crc, "big")):
                raise OSError("Invalid PNG EXIF chunk")
            return payload
        skip_bytes(length + 4)


def _scan_png_exif_bytes(buf, filename: str = "") -> Optional[bytes]:
    """Scan an in-memory or mmap'd PNG buffer for its ``eXIf`` payload without decoding pixels."""
    with memoryview(buf) as view:
        total = len(view)
        pos = 0

        def read_exact(n):
            nonlocal pos
            if pos + n > total:
                raise OSError("Truncated PNG metadata")
            out = bytes(view[pos:pos + n])
            pos += n
            return out

        def skip_bytes(n):
            nonlocal pos
            if pos + n > total:
                raise OSError("Truncated PNG metadata")
            pos += n

        return _scan_png_exif_io(read_exact, skip_bytes, filename)


def read_image_exif(image):
    """Read EXIF without PNG's getexif() forcing a full pixel decode."""
    if getattr(image, "format", None) != "PNG":
        return image.getexif()
    from PIL import Image

    exif = Image.Exif()
    data = image.info.get("exif")
    if not data:
        stream = getattr(image, "fp", None)
        if stream is None:
            return exif
        filename = getattr(image, "filename", "")
        position = stream.tell()
        try:
            mapping = mmap.mmap(stream.fileno(), 0, access=mmap.ACCESS_READ)
        except (AttributeError, OSError, ValueError):
            mapping = None
        finally:
            if stream.tell() != position:
                stream.seek(position)
        if mapping is not None:
            with mapping:
                data = _scan_png_exif_bytes(mapping, filename)
        else:
            try:
                stream.seek(0)
                data = _scan_png_exif_io(stream.read, lambda n: stream.seek(n, 1), filename)
            finally:
                stream.seek(position)
        if data is None:
            return exif
    if len(data) > _PNG_EXIF_LIMIT:
        raise SourceExifTooLarge(getattr(image, "filename", ""), len(data), _PNG_EXIF_LIMIT)
    exif.load(data)
    return exif


_EXPORT_IFD0_TAGS = {270, 271, 272, 282, 283, 296, 305, 306, 315, 33432}
_EXIF_IFD, _GPS_IFD = 0x8769, 0x8825
_EXPORT_EXIF_DROP = {37500, 40962, 40963}
_EXIF_TAG_TYPES = {
    0x8831: ("StandardOutputSensitivity", 4), 0x8832: ("RecommendedExposureIndex", 4),
    0x8833: ("ISOSpeed", 4), 0x9286: ("UserComment", 7),
    0x9400: ("AmbientTemperature", 10), 0x9401: ("Humidity", 5),
    0x9402: ("Pressure", 5), 0x9403: ("WaterDepth", 10),
    0x9404: ("Acceleration", 5), 0x9405: ("CameraElevationAngle", 10),
    0xA300: ("FileSource", 7), 0xA301: ("SceneType", 7), 0xA302: ("CFAPattern", 7),
}


def _register_exif_tag_types() -> None:
    from PIL import TiffTags
    group = TiffTags.TAGS_V2_GROUPS[_EXIF_IFD]
    for tag, (name, typ) in _EXIF_TAG_TYPES.items():
        if tag not in group:
            group[tag] = TiffTags.TagInfo(tag, name, typ, 1 if typ != 7 else 0)


def _blank(value) -> bool:
    if isinstance(value, str):
        return not value.strip("\x00 ")
    return value != value if isinstance(value, numbers.Real) else False


def _sanitize_exif(src):
    from PIL import Image
    _register_exif_tag_types()
    out = Image.Exif()
    out.endian = "<"
    for tag in _EXPORT_IFD0_TAGS:
        if tag in src and not _blank(src[tag]):
            out[tag] = src[tag]
    out[274] = 1
    exif_ifd = {k: v for k, v in src.get_ifd(_EXIF_IFD).items()
                if k not in _EXPORT_EXIF_DROP and k != 0xA005 and not _blank(v)}
    if exif_ifd:
        out[_EXIF_IFD] = exif_ifd
    gps_ifd = {k: v for k, v in src.get_ifd(_GPS_IFD).items() if not _blank(v)}
    if 2 in gps_ifd and 4 in gps_ifd:
        out[_GPS_IFD] = gps_ifd
    return out if len(out) > 1 else None


def export_exif(exif_bytes: bytes):
    """Parse source EXIF into a sanitized, upright PIL Exif (or None)."""
    if not exif_bytes:
        return None
    try:
        from PIL import Image
        src = Image.Exif()
        src.load(exif_bytes)
        return _sanitize_exif(src)
    except Exception:
        get_logger(__name__).debug("Source EXIF parse failed", exc_info=True)
        return None


def _serialize_export_exif(meta) -> bytes:
    if meta is None:
        return b""
    try:
        return meta.tobytes()
    except (AttributeError, IndexError, KeyError, OverflowError, OSError, struct.error, TypeError, ValueError):
        get_logger(__name__).debug("Export skipped unserializable source EXIF", exc_info=True)
        return b""


def _png_insert_exif(png: bytes, tiff_exif: bytes) -> bytes:
    """Insert an eXIf chunk right after IHDR; the pixel data is untouched."""
    ihdr_end = 8 + 8 + 13 + 4
    if png[12:16] != b"IHDR":
        raise ValueError("not a PNG produced by cv2")
    chunk = (struct.pack(">I", len(tiff_exif)) + b"eXIf" + tiff_exif
             + struct.pack(">I", zlib.crc32(b"eXIf" + tiff_exif)))
    return png[:ihdr_end] + chunk + png[ihdr_end:]


def _write_png_chunk(handle, kind, data):
    handle.write(struct.pack('>I4s', len(data), kind))
    handle.write(data)
    handle.write(struct.pack('>I', zlib.crc32(data, zlib.crc32(kind))))


def _write_png_metadata(handle, exif, profile):
    if exif is not None:
        _write_png_chunk(handle, b'eXIf', exif.tobytes()[6:])
    if profile:
        _write_png_chunk(handle, b'iCCP', b'ICC\0\0' + zlib.compress(profile))


def _write_encoded_jpeg(handle, encoded, exif, profile, should_cancel):
    pixels = memoryview(encoded).cast('B')
    if bytes(pixels[:2]) != b'\xff\xd8':
        raise ValueError('Invalid encoded JPEG')
    exif_bytes, count = _validate_jpeg_metadata(exif, profile)
    segment_size = 65519
    _check_write_cancelled(should_cancel)
    handle.write(pixels[:2])
    if exif_bytes:
        handle.write(b'\xff\xe1' + struct.pack('>H', len(exif_bytes) + 2))
        handle.write(exif_bytes)
    for index in range(count):
        _check_write_cancelled(should_cancel)
        data = b'ICC_PROFILE\0' + bytes((index + 1, count)) + profile[index * segment_size:(index + 1) * segment_size]
        handle.write(b'\xff\xe2' + struct.pack('>H', len(data) + 2))
        handle.write(data)
    for start in range(2, len(pixels), 65536):
        _check_write_cancelled(should_cancel)
        handle.write(pixels[start:start + 65536])


def _write_opencv_jpeg(handle, image, params, exif, profile, should_cancel):
    from core.resource_policy import require_memory
    pixels, samples = image.shape[0] * image.shape[1], (image.shape[2] if image.ndim == 3 else 1)
    encoded_bound = pixels * 32 + 1024 ** 2
    require_memory(encoded_bound * 3 + pixels * (samples * 2 + 8) + 256 * 1024
                   + image.nbytes + _exif_len(exif) * 3 + len(profile) * 3)
    _check_write_cancelled(should_cancel)
    if image.dtype == np.uint16:
        image = to_display_uint8(image)
    ok, encoded = cv2.imencode('.jpg', image, params)
    if not ok:
        raise ValueError('JPEG encoding failed')
    _check_write_cancelled(should_cancel)
    _write_encoded_jpeg(handle, encoded, exif, profile, should_cancel)


_TIFF_STRIP_TARGET_BYTES = 4 * 1024 ** 2
_BOUNDED_WRITE_THRESHOLD = 32 * 1024 ** 2
_CLASSIC_TIFF_LIMIT = 2 ** 32


def _check_write_cancelled(should_cancel):
    if should_cancel is not None and should_cancel():
        from core.registration import RegistrationCancelled
        raise RegistrationCancelled()


def _write_row_count(shape, dtype):
    row_bytes = shape[1] * (shape[2] if len(shape) == 3 else 1) * dtype.itemsize
    return min(128, shape[0], max(1, _TIFF_STRIP_TARGET_BYTES // row_bytes))


def _image_write_rows(image, *, scratch_factor=3, codec_scratch=0, metadata_bytes=0,
                      strip_tables=False, allow_float_gray=False, out_dtype=None):
    from core.resource_policy import require_memory
    effective_dtype = np.dtype(out_dtype) if out_dtype is not None else np.dtype(image.dtype)
    float_out_ok = (allow_float_gray and (
        image.dtype == np.float32 or (effective_dtype == np.float32 and np.issubdtype(image.dtype, np.floating))))
    if (image.ndim not in (2, 3) or (image.ndim == 3 and image.shape[2] not in (3, 4))
            or (image.dtype not in (np.uint8, np.uint16) and not float_out_ok) or min(image.shape[:2]) < 1):
        raise ValueError('Unsupported pixel layout or sample type for bounded export')
    samples = image.shape[2] if image.ndim == 3 else 1
    row_bytes = image.shape[1] * samples * effective_dtype.itemsize
    rows = _write_row_count(image.shape, effective_dtype)
    tables = ((image.shape[0] + rows - 1) // rows * 256) if strip_tables else 0
    require_memory(row_bytes * rows * scratch_factor + codec_scratch + metadata_bytes * 6 + tables)
    return rows


def _tiff_write_rows(image, exif, profile, options, *, out_dtype=None):
    compressed = options.get(cv2.IMWRITE_TIFF_COMPRESSION, 1) != 1
    return _image_write_rows(
        image, scratch_factor=8 if compressed else 3, codec_scratch=1024 ** 2 if compressed else 0,
        metadata_bytes=len(profile) + _exif_len(exif), strip_tables=True,
        allow_float_gray=True, out_dtype=out_dtype)


def _exif_tiff_entries(exif):
    if exif is None:
        return {}
    data = exif.tobytes()[6:]
    sizes = {1: 1, 2: 1, 3: 2, 4: 4, 5: 8, 6: 1, 7: 1, 8: 2, 9: 4, 10: 8, 11: 4, 12: 8, 13: 4, 16: 8, 17: 8, 18: 8}

    def directory(offset):
        entries = {}
        for index in range(struct.unpack_from('<H', data, offset)[0]):
            pos = offset + 2 + index * 12
            tag, typ, count = struct.unpack_from('<HHI', data, pos)
            value = data[pos + 8:pos + 12]
            if tag in (_EXIF_IFD, _GPS_IFD):
                entries[tag] = (typ, 1, directory(struct.unpack('<I', value)[0]))
            else:
                length = sizes[typ] * count
                if length > 4:
                    start = struct.unpack('<I', value)[0]
                    value = data[start:start + length]
                entries[tag] = (typ, count, value[:length])
        return entries

    return directory(struct.unpack_from('<I', data, 4)[0])


def _pack_tiff_directory(entries, offset, bigtiff):
    size, (count_size, entry_size) = (8 if bigtiff else 4), ((8, 20) if bigtiff else (2, 12))
    cursor = offset + count_size + len(entries) * entry_size + size
    records, extra = [], bytearray()
    for tag, (typ, count, value) in sorted(entries.items()):
        nested = isinstance(value, dict)
        if nested or len(value) > size:
            padding = (-cursor) % size
            extra.extend(b'\0' * padding)
            cursor += padding
            payload = _pack_tiff_directory(value, cursor, bigtiff)[0] if nested else value
            if nested:
                typ = 16 if cursor >= 2 ** 32 else 4
            pointer = struct.pack('<Q' if (nested and typ == 16) or (not nested and bigtiff) else '<I', cursor)
            extra.extend(payload)
            cursor += len(payload)
            value = pointer
        records.append(struct.pack('<HHQ' if bigtiff else '<HHI', tag, typ, count) + value.ljust(size, b'\0'))
    body = struct.pack('<Q' if bigtiff else '<H', len(entries))
    extra.extend(b'\0' * ((-cursor) % size))
    return body + b''.join(records) + b'\0' * size + extra, offset + len(body) + len(entries) * entry_size


_TIFF_EXIF_TYPES = {
    1: ("B", "<u1"), 3: ("H", "<u2"), 4: ("I", "<u4"), 5: ("2I", "<u4"),
    6: ("b", "<i1"), 7: ("B", "<u1"), 8: ("h", "<i2"), 9: ("i", "<i4"),
    10: ("2i", "<i4"), 11: ("f", "<f4"), 12: ("d", "<f8"), 13: ("I", "<u4"),
}
_TIFF_TYPE_SIZES = {1: 1, 2: 1, 3: 2, 4: 4, 5: 8, 6: 1, 7: 1, 8: 2, 9: 4, 10: 8,
                    11: 4, 12: 8, 13: 4, 16: 8, 17: 8, 18: 8}
_EXIF_PARTS_MAX_BYTES = 4 * 1024 * 1024


def _exif_flat_tag(code, typ, count, raw):
    """One entry of a sanitized EXIF IFD0 as a tifffile extratag, or None."""
    if not count or len(raw) != _TIFF_TYPE_SIZES.get(typ, -1) * count:
        return None
    if typ == 2:
        try:
            return (code, "s", 0, raw.split(b"\0", 1)[0].decode("ascii"), False)
        except UnicodeDecodeError:
            return None
    spec = _TIFF_EXIF_TYPES.get(typ)
    if spec is None:
        return None
    dtype, fmt = spec
    values = np.frombuffer(raw, dtype=np.dtype(fmt)).tolist()
    values = values[0] if typ not in (5, 10) and count == 1 else tuple(values)
    return (code, dtype, count, values, False)


def _tiff_exif_parts(exif, *, exclude_ifd0=()):
    """Split sanitized EXIF into tifffile extratags and EXIF/GPS sub-IFDs."""
    if not exif or len(exif) > 16 * 1024 * 1024:
        return [], {}
    try:
        meta = export_exif(exif)
        if meta is None:
            return [], {}
        entries = _exif_tiff_entries(meta)
        for code in exclude_ifd0:
            entries.pop(code, None)
        total = sum(
            sum(len(item[2]) for item in value.values() if isinstance(item[2], bytes))
            if isinstance(value, dict) else len(value)
            for _, _, value in entries.values()
        )
        if total > _EXIF_PARTS_MAX_BYTES:
            return [], {}
        flat, nested = [], {}
        for code, (typ, count, value) in sorted(entries.items()):
            if isinstance(value, dict):
                nested[code] = value
            elif (tag := _exif_flat_tag(code, typ, count, value)) is not None:
                flat.append(tag)
    except (ImportError, EOFError, IndexError, KeyError, OverflowError, OSError,
            struct.error, SyntaxError, TypeError, ValueError):
        get_logger(__name__).debug("TIFF export skipped unparsable source EXIF", exc_info=True)
        return [], {}
    return flat, nested


def _append_tiff_exif_ifds(fh, nested):
    """Append EXIF/GPS sub-IFDs to a staged, little-endian TIFF.

    The replacement first IFD keeps the original entry records and next
    pointer, so pixel strips and out-of-line tag payloads stay in place.
    Write failures propagate to the caller's atomic export.
    """
    if not nested:
        return False
    fh.seek(0)
    header = fh.read(16)
    magic = header[:4]
    if len(header) != 16 or magic not in (b"II*\0", b"II+\0"):
        return False
    big = magic == b"II+\0"
    count_size, entry_size, field_size = (8, 20, 8) if big else (2, 12, 4)
    pointer_format, pointer_offset = ("<Q", 8) if big else ("<I", 4)
    count_format = "<Q" if big else "<H"
    fh.seek(struct.unpack_from(pointer_format, header, pointer_offset)[0])
    raw_count = fh.read(count_size)
    if len(raw_count) != count_size:
        return False
    count = struct.unpack(count_format, raw_count)[0]
    if not 0 < count <= 1024:
        return False
    entries_size = count * entry_size
    table = fh.read(entries_size + field_size)
    if len(table) != entries_size + field_size:
        return False
    records = {struct.unpack_from("<H", table, index)[0]: table[index:index + entry_size]
               for index in range(0, entries_size, entry_size)}
    size = fh.seek(0, os.SEEK_END)
    padding = (-size) % 8
    new_offset = size + padding
    tags = sorted(records.keys() | nested.keys())
    cursor = new_offset + count_size + len(tags) * entry_size + field_size
    extra = bytearray()
    for tag, directory in sorted(nested.items()):
        pad = (-cursor) % field_size
        extra.extend(b"\0" * pad)
        cursor += pad
        if not big and cursor >= _CLASSIC_TIFF_LIMIT:
            return False
        try:
            payload, _next = _pack_tiff_directory(directory, cursor, big)
        except struct.error:
            return False
        typ = 16 if cursor >= _CLASSIC_TIFF_LIMIT else 4
        records[tag] = struct.pack("<HHQ" if big else "<HHI", tag, typ, 1) + struct.pack(pointer_format, cursor)
        extra.extend(payload)
        cursor += len(payload)
    if not big and cursor >= _CLASSIC_TIFF_LIMIT:
        return False

    fh.write(b"\0" * padding)
    fh.write(struct.pack(count_format, len(tags)))
    fh.write(b"".join(records[tag] for tag in tags))
    fh.write(table[entries_size:])
    fh.write(extra)
    fh.seek(pointer_offset)
    fh.write(struct.pack(pointer_format, new_offset))
    return True


def _tiff_header(shape, dtype, exif, icc_profile, rows_per_strip, *, bigtiff=False,
                 offset=0, strip_offsets=None, strip_counts=None, compression=1, predictor=1, options=None):
    samples, (height, width) = (shape[2] if len(shape) == 3 else 1), shape[:2]
    count = (height + rows_per_strip - 1) // rows_per_strip
    entries = _exif_tiff_entries(exif)

    def integers(tag, values, typ=3):
        entries[tag] = (typ, len(values), struct.pack('<' + {3: 'H', 4: 'I', 16: 'Q'}[typ] * len(values), *values))

    integers(256, (width,), 4)
    integers(257, (height,), 4)
    integers(258, (dtype.itemsize * 8,) * samples)
    if dtype == np.float32:
        integers(339, (3,) * samples)
    integers(259, (compression,))
    integers(262, (2 if samples > 1 else 1,))
    integers(277, (samples,))
    integers(278, (rows_per_strip,), 4)
    integers(284, (1,))
    options = options or {}
    if cv2.IMWRITE_TIFF_RESUNIT in options:
        integers(296, (options[cv2.IMWRITE_TIFF_RESUNIT],))
    for flag, tag in ((cv2.IMWRITE_TIFF_XDPI, 282), (cv2.IMWRITE_TIFF_YDPI, 283)):
        if flag in options:
            entries[tag] = (5, 1, struct.pack('<II', options[flag], 1))
    if predictor != 1:
        integers(317, (predictor,))
    if samples == 4:
        integers(338, (2,))
    if icc_profile:
        entries[34675] = (7, len(icc_profile), icc_profile)
    typ = 16 if bigtiff else 4
    integers(273, strip_offsets if strip_offsets is not None else (0,) * count, typ)
    integers(279, strip_counts if strip_counts is not None else (0,) * count, typ)
    head = (b'II+\0\x08\0\0\0' + struct.pack('<Q', 16) if bigtiff
            else b'II*\0' + struct.pack('<I', 8)) if offset == 0 else b''
    directory, next_pointer = _pack_tiff_directory(entries, offset + len(head), bigtiff)
    return head + directory, next_pointer


def _compressed_tiff_strip(strip, params):
    import io
    import tifffile
    options = list(params) + [getattr(cv2, 'IMWRITE_TIFF_ROWSPERSTRIP', 278), strip.shape[0]]
    ok, encoded = cv2.imencode('.tif', strip, options)
    if not ok:
        raise ValueError('TIFF band encoding failed')
    with tifffile.TiffFile(io.BytesIO(encoded)) as source:
        page = source.pages[0]
        if len(page.dataoffsets) != 1 or page.photometric not in (1, 2):
            raise ValueError('TIFF compression does not support independent RGB strips')
        start, length = page.dataoffsets[0], page.databytecounts[0]
        return memoryview(encoded).cast('B')[start:start + length], int(page.compression), int(page.predictor)


def _write_tiff_page(handle, image, exif, profile, params, should_cancel, bigtiff, *, float32_output: bool = False):
    from core.frame_storage import frame_region
    options = _parse_options(params)
    out_dtype = np.dtype('float32') if float32_output else np.dtype(image.dtype)
    rows = _tiff_write_rows(image, exif, profile, options, out_dtype=out_dtype)
    compression = options.get(cv2.IMWRITE_TIFF_COMPRESSION, 1)
    if compression not in (1, 5, 8, 32946, 32773):
        raise ValueError('Bounded TIFF supports uncompressed, LZW, Deflate and PackBits')
    offset = handle.tell()
    _check_write_cancelled(should_cancel)
    first, predictor = None, 1
    def norm_f32(strip):
        return to_normalized_float32(strip) if float32_output and strip.dtype != np.float32 else strip

    if compression != 1:
        with frame_region(image, np.s_[:rows]) as first_strip:
            first, actual, predictor = _compressed_tiff_strip(norm_f32(first_strip), params)
        if actual != compression:
            raise ValueError('TIFF codec changed the requested compression')
    header, next_pointer = _tiff_header(image.shape, out_dtype, exif, profile, rows, bigtiff=bigtiff, offset=offset,
                                        compression=compression, predictor=predictor, options=options)
    handle.write(header)
    del header
    offsets, counts, samples = [], [], (image.shape[2] if image.ndim == 3 else 1)

    def write_strip(pixels):
        position = handle.tell()
        if not bigtiff and position + len(pixels) >= _CLASSIC_TIFF_LIMIT:
            raise ImageWriteError('tiff_too_large', 'Classic TIFF exceeds the 4 GiB limit; use BigTIFF.')
        handle.write(pixels)
        offsets.append(position)
        counts.append(len(pixels))

    if compression != 1:
        _check_write_cancelled(should_cancel)
        write_strip(first)
        del first
        remaining_starts, workers = range(rows, image.shape[0], rows), 1
        if len(remaining_starts) >= 3 and image.nbytes >= 4 * 1024 ** 2:
            from core.resource_policy import probe_memory, ram_budget
            from utils.platform_utils import cpu_limits
            per_worker_bytes = image.shape[1] * samples * out_dtype.itemsize * rows * 8 + 1024 ** 2
            fixed_bytes = (len(remaining_starts) + 1) * 256 + (len(profile) + _exif_len(exif)) * 6
            budget = ram_budget(probe_memory()) - fixed_bytes
            physical, logical, cpu_limit, _ = cpu_limits()
            cpu_cap = min(physical, logical, int(cpu_limit)) if cpu_limit > 0 else min(physical, logical)
            workers = max(1, min(6, cpu_cap, len(remaining_starts), budget // per_worker_bytes))

        def encode_strip(start):
            with frame_region(image, np.s_[start:start + rows]) as strip:
                pixels, actual, strip_predictor = _compressed_tiff_strip(norm_f32(strip), params)
            if actual != compression or strip_predictor != predictor:
                raise ValueError('TIFF codec changed strip layout')
            return pixels

        if workers <= 1:
            for start in remaining_starts:
                _check_write_cancelled(should_cancel)
                write_strip(encode_strip(start))
        else:
            starts = iter(remaining_starts)
            with ThreadPoolExecutor(max_workers=workers) as pool:
                window = deque()
                try:
                    for _ in range(min(2 * workers, len(remaining_starts))):
                        _check_write_cancelled(should_cancel)
                        window.append(pool.submit(encode_strip, next(starts)))
                    while window:
                        _check_write_cancelled(should_cancel)
                        if not window[0].done():
                            wait((window[0],), timeout=0.05)
                            continue
                        write_strip(window.popleft().result())
                        if (start := next(starts, None)) is not None:
                            window.append(pool.submit(encode_strip, start))
                finally:
                    for future in window:
                        future.cancel()
    else:
        for start in range(0, image.shape[0], rows):
            _check_write_cancelled(should_cancel)
            with frame_region(image, np.s_[start:start + rows]) as strip:
                strip = norm_f32(strip)
                if samples > 1:
                    strip = strip[..., ::-1] if _is_bgr_rev(strip) else cv2.cvtColor(strip, _rgb_code(samples))
                strip = np.ascontiguousarray(strip, dtype=strip.dtype.newbyteorder('<'))
                with memoryview(strip).cast('B') as pixels:
                    write_strip(pixels)
    _check_write_cancelled(should_cancel)
    end = handle.tell()
    header, _ = _tiff_header(image.shape, out_dtype, exif, profile, rows, bigtiff=bigtiff, offset=offset,
                             strip_offsets=offsets, strip_counts=counts, compression=compression, predictor=predictor, options=options)
    handle.seek(offset)
    handle.write(header)
    handle.seek(end)
    return next_pointer


def _tiff_uses_bigtiff(page_specs, exif, profile, params, should_cancel, page_metadata, *, float32_output: bool = False):
    from math import prod
    from core.resource_policy import require_memory
    if page_specs is None:
        return True
    options = _parse_options(params)
    compression = options.get(cv2.IMWRITE_TIFF_COMPRESSION, 1)
    metadata_bytes = (max((len(raw) + len(icc) for raw, icc in page_metadata), default=0)
                      if page_metadata is not None else len(profile) + _exif_len(exif))
    largest_table = 0
    for shape, dtype in page_specs:
        _check_write_cancelled(should_cancel)
        eff_dtype = np.dtype('float32') if float32_output else dtype
        if (len(shape) not in (2, 3) or min(shape[:2]) < 1 or (len(shape) == 3 and shape[2] not in (3, 4))
                or eff_dtype not in (np.dtype('uint8'), np.dtype('uint16'), np.dtype('float32'))):
            raise ValueError('Unsupported TIFF page specification')
        rows = _write_row_count(shape, eff_dtype)
        largest_table = max(largest_table, (shape[0] + rows - 1) // rows * 256)
    require_memory(largest_table + metadata_bytes * 6)
    position = 0
    for index, (shape, dtype) in enumerate(page_specs):
        _check_write_cancelled(should_cancel)
        eff_dtype = np.dtype('float32') if float32_output else dtype
        rows = _write_row_count(shape, eff_dtype)
        strips = (shape[0] + rows - 1) // rows
        if page_metadata is not None:
            raw, profile = page_metadata[index]
            exif = export_exif(raw)
        header, _ = _tiff_header(shape, eff_dtype, exif, profile if len(shape) == 3 else b'', rows,
                                 compression=compression, predictor=2 if compression != 1 else 1, options=options)
        position = (position + 1) // 2 * 2 + (len(header) if index == 0 else len(header) - 4)
        raw_bytes = prod(shape) * eff_dtype.itemsize
        position += raw_bytes if compression == 1 else raw_bytes * 2 + strips * 1024
        if position >= _CLASSIC_TIFF_LIMIT:
            return True
    return False


def _write_streamed_tiff(path, image, should_cancel=None, exif=None, icc_profile=b'', params=None,
                         allow_transparency=False, page_specs=None, raise_on_error=False,
                         page_metadata=None, float32_output: bool = False):
    single = isinstance(image, np.ndarray)
    pages = (image,) if single else image
    if page_specs is None and (single or isinstance(image, (list, tuple))):
        page_specs = [(pixels.shape, pixels.dtype) for pixels in pages]
    if page_specs is not None:
        page_specs = tuple((tuple(shape), np.dtype(dtype)) for shape, dtype in page_specs)
        if not page_specs:
            return False
    if page_metadata is not None:
        page_metadata = tuple(page_metadata)
        if page_specs is not None and len(page_metadata) != len(page_specs):
            raise ValueError('TIFF page metadata count differs from the declared layout')
    params = get_imwrite_params('.tif') if params is None else params
    _check_write_cancelled(should_cancel)
    bigtiff = _tiff_uses_bigtiff(page_specs, exif, icc_profile, params, should_cancel,
                                 page_metadata, float32_output=float32_output)
    reading_page = False

    def write_pages(handle, _temporary):
        nonlocal reading_page
        previous, iterator, page_index = None, iter(pages), 0
        while True:
            reading_page = True
            try:
                pixels = next(iterator)
            except StopIteration:
                reading_page = False
                break
            reading_page = False
            _check_write_cancelled(should_cancel)
            if page_specs is not None:
                if page_index >= len(page_specs):
                    raise ValueError('More TIFF pages than the declared layout')
                shape, dtype = page_specs[page_index]
                samples = pixels.shape[2] if pixels.ndim == 3 else 1
                max_samples = shape[2] if len(shape) == 3 else 1
                if (pixels.shape[0] > shape[0] or pixels.shape[1] > shape[1]
                        or samples > max_samples or pixels.dtype.itemsize > dtype.itemsize):
                    raise ValueError('TIFF page exceeds its declared layout bound')
            if page_metadata is None:
                page_exif, page_profile = exif, icc_profile
            else:
                if page_index >= len(page_metadata):
                    raise ValueError('More TIFF pages than the supplied metadata')
                raw_exif, page_profile = page_metadata[page_index]
                page_exif = export_exif(raw_exif)
            page_index += 1
            if not allow_transparency and pixels.ndim == 3 and pixels.shape[2] == 4:
                from core.image_loader import _has_transparency
                if _has_transparency(pixels):
                    return False
            if previous is not None:
                handle.write(b'\0' * ((-handle.tell()) % (8 if bigtiff else 2)))
                position = handle.tell()
                handle.seek(previous)
                handle.write(struct.pack('<Q' if bigtiff else '<I', position))
                handle.seek(position)
            previous = _write_tiff_page(
                handle, pixels, page_exif, page_profile if pixels.ndim == 3 else b'', params,
                should_cancel, bigtiff, float32_output=float32_output)
            del pixels
        if previous is None:
            return False
        if page_specs is not None and page_index != len(page_specs):
            raise ValueError('Fewer TIFF pages than the declared layout')
        if page_metadata is not None and page_index != len(page_metadata):
            raise ValueError('Fewer TIFF pages than the supplied metadata')
        return True

    from core.registration import RegistrationCancelled
    try:
        return atomic_temp_write(path, write_pages, prefix='tmp', suffix='.tif', mode='w+b',
                                 should_cancel=should_cancel, cancel_error=RegistrationCancelled)
    except (OSError, ValueError, cv2.error):
        if reading_page or raise_on_error:
            raise
        return False


def _write_streamed_png(handle, image, params, exif, profile, should_cancel):
    from core.frame_storage import frame_region
    rows = _image_write_rows(image, scratch_factor=5, codec_scratch=512 * 1024,
                             metadata_bytes=len(profile) + _exif_len(exif))
    options = _parse_options(params)
    if options.keys() - {cv2.IMWRITE_PNG_COMPRESSION, cv2.IMWRITE_PNG_STRATEGY, cv2.IMWRITE_PNG_BILEVEL} or options.get(cv2.IMWRITE_PNG_BILEVEL, 0):
        raise ValueError('Bounded PNG supports standard 8/16-bit grayscale, RGB and RGBA')
    level = options.get(cv2.IMWRITE_PNG_COMPRESSION, 3)
    strategy = options.get(cv2.IMWRITE_PNG_STRATEGY,
                           zlib.Z_DEFAULT_STRATEGY if cv2.IMWRITE_PNG_COMPRESSION in options else zlib.Z_RLE)
    compressor = zlib.compressobj(level, zlib.DEFLATED, 15, 8, strategy)
    samples = image.shape[2] if image.ndim == 3 else 1
    handle.write(b'\x89PNG\r\n\x1a\n')
    _write_png_chunk(handle, b'IHDR', struct.pack(
        '>IIBBBBB', image.shape[1], image.shape[0], image.dtype.itemsize * 8, {1: 0, 3: 2, 4: 6}[samples], 0, 0, 0))
    _write_png_metadata(handle, exif, profile)
    row_bytes = image.shape[1] * samples * image.dtype.itemsize
    filtered = np.empty((min(rows, image.shape[0]), row_bytes + 1), np.uint8)
    from core._native import load_native
    native = load_native()
    pack_fn = getattr(native, 'pack_png_scanlines', None) if native is not None else None
    pack_threads = 0
    if pack_fn is not None:
        from core.resource_policy import native_thread_ceiling
        pack_threads = native_thread_ceiling()
    for start in range(0, image.shape[0], rows):
        _check_write_cancelled(should_cancel)
        with frame_region(image, np.s_[start:start + rows]) as strip:
            target = filtered[:len(strip)]
            if pack_fn is not None and strip.dtype in (np.uint8, np.uint16) and strip.dtype.isnative:
                pack_fn(np.require(strip, requirements=('C', 'A')), target, pack_threads)
            else:
                if samples > 1:
                    strip = cv2.cvtColor(strip, _rgb_code(samples))
                strip = np.ascontiguousarray(strip, dtype=strip.dtype.newbyteorder('>'))
                target[:, 0] = 0
                target[:, 1:] = strip.view(np.uint8).reshape(len(strip), row_bytes)
            if (encoded := compressor.compress(memoryview(target).cast('B'))):
                _write_png_chunk(handle, b'IDAT', encoded)
    if (encoded := compressor.flush()):
        _write_png_chunk(handle, b'IDAT', encoded)
    _write_png_chunk(handle, b'IEND', b'')


def _encode_mapped_jpeg(image, handle, settings):
    """Use Pillow's registered plugin handler without Image.save's pixel copy."""
    from PIL import Image, JpegImagePlugin
    writer = Image.SAVE.get(JpegImagePlugin.JpegImageFile.format)
    if writer is None:
        raise RuntimeError('Pillow does not provide a registered JPEG encoder')
    image.encoderinfo = settings
    writer(image, handle, '')


def _write_streamed_jpeg(handle, image, params, exif, profile, should_cancel):
    import tempfile
    from PIL import Image
    from core.frame_storage import frame_region, require_disk_space, scratch_directory, select_scratch
    from core.resource_policy import require_memory
    options = _parse_options(params)
    progressive, optimize = bool(options.get(cv2.IMWRITE_JPEG_PROGRESSIVE, 0)), bool(options.get(cv2.IMWRITE_JPEG_OPTIMIZE, 0))
    subsampling = 2
    sampling_flag = getattr(cv2, 'IMWRITE_JPEG_SAMPLING_FACTOR', None)
    if sampling_flag in options and not (progressive or optimize):
        subsampling = {cv2.IMWRITE_JPEG_SAMPLING_FACTOR_444: 0, cv2.IMWRITE_JPEG_SAMPLING_FACTOR_422: 1,
                       cv2.IMWRITE_JPEG_SAMPLING_FACTOR_420: 2}.get(options.pop(sampling_flag))
    if subsampling is None or options.keys() - {cv2.IMWRITE_JPEG_QUALITY, cv2.IMWRITE_JPEG_PROGRESSIVE, cv2.IMWRITE_JPEG_OPTIMIZE}:
        return _write_opencv_jpeg(handle, image, params, exif, profile, should_cancel)
    rows, gray = _image_write_rows(image), image.ndim == 2
    size = image.shape[0] * image.shape[1] * (1 if gray else 4)
    exif_bytes = exif.tobytes() if exif else b''
    scratch = (max(128 * 1024, image.shape[1] * 256) + rows * image.shape[1] * 12 + len(exif_bytes) * 2 + len(profile) * 4
               + (image.shape[0] * image.shape[1] * 8 if progressive or optimize else 0))
    require_memory(scratch)
    with scratch_directory():
        directory = select_scratch(size)
        require_disk_space(size, directory)
        with tempfile.TemporaryFile(dir=directory) as raw:
            for start in range(0, image.shape[0], rows):
                _check_write_cancelled(should_cancel)
                with frame_region(image, np.s_[start:start + rows]) as source:
                    strip = to_display_uint8(source)
                    if not gray:
                        strip = cv2.cvtColor(strip, cv2.COLOR_BGRA2RGBA if strip.shape[2] == 4 else cv2.COLOR_BGR2RGBA)
                    raw.write(memoryview(np.ascontiguousarray(strip)).cast('B'))
            raw.flush()
            with mmap.mmap(raw.fileno(), 0, access=mmap.ACCESS_READ) as mapping:
                mode = 'L' if gray else 'RGBX'
                mapped = Image.frombuffer(mode, (image.shape[1], image.shape[0]), mapping, 'raw', mode, 0, 1)

                class CancellableOutput:
                    def write(self, data):
                        _check_write_cancelled(should_cancel)
                        return handle.write(data)
                    def flush(self):
                        return handle.flush()

                try:
                    _encode_mapped_jpeg(mapped, CancellableOutput(), dict(
                        quality=options.get(cv2.IMWRITE_JPEG_QUALITY, 95), subsampling=subsampling,
                        exif=exif_bytes, icc_profile=profile or None, progressive=progressive, optimize=optimize))
                finally:
                    mapped.close()


def _write_encoded_png(handle, encoded, exif, profile, should_cancel):
    pixels, ihdr_end = memoryview(encoded).cast('B'), 33
    if len(pixels) < ihdr_end or bytes(pixels[:8]) != b'\x89PNG\r\n\x1a\n' or bytes(pixels[12:16]) != b'IHDR':
        raise ValueError('Invalid encoded PNG')
    _check_write_cancelled(should_cancel)
    handle.write(pixels[:ihdr_end])
    _write_png_metadata(handle, exif, profile)
    chunk_bytes = 4 * 1024 * 1024
    for offset in range(ihdr_end, len(pixels), chunk_bytes):
        _check_write_cancelled(should_cancel)
        handle.write(pixels[offset:offset + chunk_bytes])


_FAST_PNG_MAX_IMAGE_BYTES = 256 * 1024 * 1024  # 8K-10K uint8 BGR/BGRA; ram_budget guard below is the real admission control


def _try_fast_png_encode(handle, image, params, meta, profile, should_cancel) -> bool:
    if (image.dtype != np.uint8 or image.nbytes > _FAST_PNG_MAX_IMAGE_BYTES or not image.flags.c_contiguous
            or not (image.ndim == 2 or (image.ndim == 3 and image.shape[2] in (3, 4)))):
        return False
    level = 3
    if params:
        if (len(params) != 2 or params[0] != cv2.IMWRITE_PNG_COMPRESSION
                or not all(isinstance(v, numbers.Integral) and not isinstance(v, bool) for v in params)
                or not 1 <= params[1] <= 9):  # level=0 is faster and zero-copy via _write_streamed_png
            return False
        level = int(params[1])
    try:
        import imagecodecs
    except ImportError:
        return False
    if (encoder := getattr(imagecodecs, 'spng_encode', None)) is None:
        return False
    from core.frame_storage import frame_region, is_mapped_frame
    from core.resource_policy import probe_memory, ram_budget
    height, width = image.shape[:2]
    samples = image.shape[2] if image.ndim == 3 else 1
    row_bytes = width * samples
    scanline_bytes = (row_bytes + 1) * height
    encoded_bound = scanline_bytes + scanline_bytes // 64 + 64 * 1024
    scratch = (3 * encoded_bound + 3 * row_bytes + 16 * 1024 ** 2
               + image.nbytes * (int(samples > 1) + int(is_mapped_frame(image))))
    if ram_budget(probe_memory()) < scratch:
        return False
    _check_write_cancelled(should_cancel)
    try:
        with frame_region(image) as pixels:
            encoded = encoder(pixels if samples == 1 else cv2.cvtColor(pixels, _rgb_code(samples)), level=level)
    except Exception:
        _check_write_cancelled(should_cancel)
        return False
    _write_encoded_png(handle, encoded, meta, profile, should_cancel)
    return True


def _try_fast_jpeg_encode(handle, image, params, meta, profile, should_cancel) -> bool:
    if (image.dtype != np.uint8 or not image.flags.c_contiguous
            or not (image.ndim == 2 or (image.ndim == 3 and image.shape[2] == 3))):
        return False
    options = _parse_options(params)
    if options.keys() - {cv2.IMWRITE_JPEG_QUALITY}:
        return False
    try:
        import imagecodecs
        bgr_cs = getattr(getattr(imagecodecs.JPEG8, 'CS', None), 'EXT_BGR', None)
        if image.ndim == 3 and bgr_cs is None:
            return False
    except (ImportError, AttributeError):
        return False
    from core.resource_policy import probe_memory, ram_budget
    if ram_budget(probe_memory()) < image.nbytes * 2 + 16 * 1024 ** 2:
        return False
    _check_write_cancelled(should_cancel)
    quality = max(0, min(100, int(options.get(cv2.IMWRITE_JPEG_QUALITY, 95))))
    try:
        encoded = imagecodecs.jpeg8_encode(image, level=quality, colorspace=bgr_cs if image.ndim == 3 else 'GRAY')
    except Exception:
        get_logger(__name__).debug("imagecodecs JPEG 8 encoding failed", exc_info=True)
        return False
    _write_encoded_jpeg(handle, encoded, meta, profile, should_cancel)
    return True


def _try_fast_webp_encode(handle, image, params, embed_exif, profile, bounded, should_cancel) -> bool:
    options = _parse_options(params)
    if (options.keys() - {cv2.IMWRITE_WEBP_QUALITY} or int(options.get(cv2.IMWRITE_WEBP_QUALITY, 101)) <= 100
            or image.dtype not in (np.uint8, np.uint16)
            or not (image.ndim == 2 or (image.ndim == 3 and image.shape[2] in (3, 4)))):
        return False
    try:
        from PIL import features
    except ImportError:
        return False
    if not features.check_module('webp'):
        return False
    if bounded:
        from core.resource_policy import require_memory
        require_memory(image.nbytes * 4)
    _check_write_cancelled(should_cancel)
    pil_img = _to_pil_image(to_display_uint8(image) if image.dtype == np.uint16 else image)
    save_kw: dict = {'format': 'WEBP', 'lossless': True, 'method': 0, 'quality': 0}
    if embed_exif:
        save_kw['exif'] = embed_exif
    if profile:
        save_kw['icc_profile'] = profile
    try:
        pil_img.save(handle, **save_kw)
    finally:
        pil_img.close()
    return True


def imwrite_auto(
    path: str, image: Optional[np.ndarray] = None, params: Optional[list] = None,
    exif: Optional[bytes] = None, icc_profile: bytes = b"", linear_dng_metadata=None,
    should_cancel=None, linear_dng_px_size_um=None, *, stream_tiff=False,
    pages: Optional[Iterable[np.ndarray]] = None, page_specs=None,
    page_metadata: Optional[Iterable[tuple[bytes, bytes]]] = None,
    raise_on_error=False, strip_exif: bool = False, float32_output: bool = False,
) -> bool:
    """Atomically save pixels; large TIFF/PNG/baseline JPEG select bounded codecs."""
    path = os.fspath(path)
    ext = os.path.splitext(path)[1].lower()
    _check_write_cancelled(should_cancel)
    _export_guards.validate_export_dimensions(path, image.shape if image is not None else None)
    if stream_tiff and ext not in ('.tif', '.tiff'):
        raise ValueError('Streaming export requires TIFF')
    embed = b"" if strip_exif else (SOURCE_EXIF if exif is None else exif)
    jpeg_exts = ('.jpg', '.jpeg', '.jpe', '.jfif')
    metadata_exts = ('.png', '.tif', '.tiff', '.webp', '.jp2') + jpeg_exts
    meta = export_exif(embed) if embed and page_metadata is None and ext in metadata_exts else None
    encoded_exif = _serialize_export_exif(meta) if ext in ('.webp', '.jp2') else b''
    if pages is not None:
        if image is not None or ext not in ('.tif', '.tiff'):
            raise ValueError('TIFF pages require a TIFF destination and no single image')
        if strip_exif and page_metadata is not None:
            page_metadata = ((b'', profile) for _, profile in page_metadata)
        return _write_streamed_tiff(path, pages, should_cancel, meta, icc_profile, params,
                                    page_specs=page_specs, raise_on_error=raise_on_error, page_metadata=page_metadata)
    if page_metadata is not None:
        raise ValueError('TIFF page metadata requires a page iterator')
    if not isinstance(image, np.ndarray):
        raise ValueError('A single image must be a NumPy array')
    if ext == '.dng':
        if linear_dng_metadata is None:
            raise ValueError('Linear DNG export requires camera metadata')
        from utils.linear_dng import _write_linear_dng_atomic
        try:
            _write_linear_dng_atomic(path, image, linear_dng_metadata,
                                     should_cancel=should_cancel, px_size_um=linear_dng_px_size_um,
                                     exif=embed)
            return True
        except OSError:
            if raise_on_error:
                raise
            return False
    if ext != '.png' and not stream_tiff and image.ndim == 3 and image.shape[2] == 4:
        from core.image_loader import _has_transparency
        if _has_transparency(image):
            return False
    profile = icc_profile if (icc_profile and image.ndim == 3 and image.shape[2] in (3, 4)) else b''
    if ext in jpeg_exts:
        _validate_jpeg_metadata(meta, profile)
    bounded = image.nbytes >= _BOUNDED_WRITE_THRESHOLD or should_cancel is not None
    if ext in ('.tif', '.tiff') and (bounded or stream_tiff or meta is not None or profile
                                     or image.dtype == np.float32 or float32_output):
        options = params or (
            get_imwrite_params('.tif') if (meta is not None or profile or stream_tiff
                                           or image.dtype == np.float32 or float32_output)
            else [cv2.IMWRITE_TIFF_COMPRESSION, 5])
        return _write_streamed_tiff(path, image, should_cancel, meta, profile, options,
                                    allow_transparency=True, raise_on_error=raise_on_error, float32_output=float32_output)
    advanced_jpeg = ext in jpeg_exts and bool(params) and any(f != cv2.IMWRITE_JPEG_QUALITY for f in params[::2])
    from core.registration import RegistrationCancelled

    def write_image(part):
        nonlocal image
        webp_written, p = False, params or []
        with open(part, 'wb') as handle:
            if ext == '.jp2':
                _write_jp2(handle, image, params, profile, should_cancel, encoded_exif[6:])
            elif ext == '.png' and _try_fast_png_encode(handle, image, p, meta, profile, should_cancel):
                pass
            elif bounded and ext == '.png':
                _write_streamed_png(handle, image, p, meta, profile, should_cancel)
            elif ext in jpeg_exts and _try_fast_jpeg_encode(handle, image, p, meta, profile, should_cancel):
                pass
            elif ext in jpeg_exts and (bounded or advanced_jpeg):
                _write_streamed_jpeg(handle, image, p, meta, profile, should_cancel)
            elif ext == '.webp' and _try_fast_webp_encode(handle, image, p, encoded_exif, profile, bounded, should_cancel):
                webp_written = True
            else:
                if bounded:
                    from core.resource_policy import require_memory
                    require_memory(image.nbytes * 4)
                if image.dtype == np.uint16 and ext not in ('.png', '.tif', '.tiff'):
                    image = to_display_uint8(image)
                ok, encoded = cv2.imencode('.jpg' if ext in jpeg_exts else ext, image, p)
                if not ok:
                    return False
                if ext == '.png':
                    _write_encoded_png(handle, encoded, meta, profile, should_cancel)
                elif ext in jpeg_exts:
                    _write_encoded_jpeg(handle, encoded, meta, profile, should_cancel)
                else:
                    handle.write(encoded)
        if not webp_written and image.dtype == np.uint8 and ext == '.webp' and (encoded_exif or profile):
            _export_guards.resave_webp_metadata(part, image, encoded_exif, profile)
        return True

    try:
        return atomic_temp_write(path, write_image, prefix='tmp', suffix=ext,
                                 should_cancel=should_cancel, cancel_error=RegistrationCancelled)
    except ImageWriteError:
        raise
    except (OSError, ValueError, cv2.error):
        if raise_on_error:
            raise
        return False


def normalize_fuse_input(images):
    """Scale uint16 stacks down to float32 in the 0-255 range the back-ends use."""
    if not any(f.dtype == np.uint16 for f in images):
        return images, False
    out = [
        f.astype(np.float32) * (255.0 / 65535.0) if f.dtype == np.uint16
        else (f if f.dtype == np.float32 else f.astype(np.float32))
        for f in images
    ]
    return out, True


def prepare_fusion_input(images, should_cancel=None):
    """Capture source references and output depth; fusion owns normalization."""
    frames, is_16bit = [], False
    for frame in images:
        _check_write_cancelled(should_cancel)
        frames.append(frame)
        is_16bit = is_16bit or frame.dtype == np.uint16
    return frames, is_16bit


def fuse_output_dtype(images) -> type:
    """Return dtype a back-end should produce for this stack."""
    return np.float32 if any(image.dtype != np.uint8 for image in images) else np.uint8


def quantize_fuse_output(result, is_16bit: bool):
    """Quantize 0-255 pixels using bounded chunks, including strided views."""
    if result is None or result.dtype == (np.uint16 if is_16bit else np.uint8):
        return result
    from core.frame_storage import create_transient_frame
    from core._native import load_native
    pixels = np.asarray(result)
    output = create_transient_frame(pixels.shape, np.uint16 if is_16bit else np.uint8)
    if (pixels.ndim in (2, 3) and pixels.size > 0
            and pixels.dtype in (np.float32, np.float64) and pixels.dtype.isnative):
        native = load_native()
        if native is not None and hasattr(native, 'of_quantize_output'):
            native.of_quantize_output(_ndarray_view(pixels), _ndarray_view(output), bool(is_16bit), 4)
            return output
    if (pixels.ndim in (2, 3) and pixels.size >= 65536
            and pixels.dtype in (np.float32, np.float64) and pixels.dtype.isnative
            and (kernels := _load_image_kernels()) is not None):
        height = pixels.shape[0]
        workers = kernels.worker_count(pixels.size, height, 128, 4)
        is_f32 = pixels.dtype == np.float32
        contig_2d = pixels.ndim == 2 or (pixels.flags.c_contiguous and output.flags.c_contiguous)
        src, dst = (_2d_view(pixels), _2d_view(output)) if contig_2d else (pixels, output)
        fn = getattr(kernels, f"quantize_{'f32' if is_f32 else 'f64'}_to_{'u16' if is_16bit else 'u8'}_{'2d' if contig_2d else '3d'}")
        if kernels.run_image_bands(height, 128, fn, src, dst, workers=workers) is not None:
            return output
    with np.nditer([pixels, output], flags=['external_loop', 'buffered', 'zerosize_ok'],
                   op_flags=[['readonly'], ['writeonly']], buffersize=128 * 1024) as chunks:
        for source, destination in chunks:
            clipped = np.clip(source, 0.0, 255.0)
            if is_16bit:
                clipped *= 65535.0 / 255.0
            if clipped.dtype.kind == 'f':
                np.rint(clipped, out=clipped)
            destination[...] = clipped
    return output[()] if pixels.ndim == 0 else output


def _exposure_mean(frame, should_cancel=None, *, normalize_uint16=False, match_rgb=False):
    _check_write_cancelled(should_cancel)
    if frame.size == 0:
        return float('nan')
    channels = frame.shape[2] if frame.ndim == 3 else 1
    normalized = frame.dtype == np.uint16 and normalize_uint16
    per_channel = match_rgb and channels >= 3
    if (not per_channel and frame.ndim in (2, 3) and frame.dtype in (np.uint8, np.uint16)
            and (not normalized or channels >= 3)):
        from core._native import load_native
        native = load_native()
        if native is not None and hasattr(native, 'of_exposure_mean') and frame.dtype.isnative:
            f_nd = _ndarray_view(frame)
            if should_cancel is None:
                return float(native.of_exposure_mean(f_nd, bool(normalized), 4))

            def weighted_strip_means():
                for y in range(0, f_nd.shape[0], 128):
                    _check_write_cancelled(should_cancel)
                    strip = f_nd[y:y + 128]
                    yield native.of_exposure_mean(strip, bool(normalized), 1) * strip.shape[0]

            total = math.fsum(weighted_strip_means())
            _check_write_cancelled(should_cancel)
            return total / f_nd.shape[0]
        if (kernels := _load_image_kernels()) is not None:
            height = frame.shape[0]
            if frame.ndim == 2:
                flat = frame
            elif channels in (1, 3) and frame.flags.c_contiguous:
                flat = frame.reshape(height, frame.shape[1] * channels)
            elif _is_bgr_rev(frame):
                flat = frame[..., ::-1].reshape(height, frame.shape[1] * 3)
            else:
                flat = None
            if flat is not None or channels >= 3:
                arr = flat if flat is not None else frame
                use_2d = flat is not None
                count = arr.size if use_2d else height * frame.shape[1] * 3
                if normalized:
                    fn = kernels.sum_u16_2d_norm_f64 if use_2d else kernels.sum_u16_3ch_norm_f64
                    workers = kernels.worker_count(count, height, 128, 8, min_elements=1_000_000)
                else:
                    prefix = 'sum_u16' if frame.dtype == np.uint16 else 'sum_u8'
                    fn = getattr(kernels, f"{prefix}_{'2d' if use_2d else '3ch'}_u64")
                    workers = 1 if use_2d else kernels.worker_count(count, height, 128, 4, min_elements=1_000_000)
                parts = kernels.run_image_bands(height, 128, fn, arr, workers=workers, should_cancel=should_cancel)
                if parts is not None:
                    return (math.fsum(parts) if normalized else sum(parts)) / count

    integer_rgb = per_channel and frame.dtype in (np.uint8, np.uint16) and not normalized
    native_rgb_sums = None
    if per_channel and normalized and frame.flags.aligned:
        from core._native import load_native
        if (native_rgb_sums := getattr(load_native(), 'of_exposure_u16_rgb_sums', None)) is not None:
            frame = _ndarray_view(frame)
    totals = np.zeros(3, np.float64) if per_channel else None
    total, count = 0.0, 0
    for y in range(0, frame.shape[0], 128):
        _check_write_cancelled(should_cancel)
        strip = frame[y:y + 128]
        if native_rgb_sums is not None:
            sums = native_rgb_sums(strip)
        elif integer_rgb:
            sums = cv2.sumElems(strip if channels <= 4 else strip[..., :3])
        else:
            if strip.ndim == 3 and channels > 3:
                strip = strip[..., :3]
            strip = np.ascontiguousarray(strip, dtype=np.float32)
            if normalized:
                strip *= 255.0 / 65535.0
            sums = cv2.sumElems(strip)
        if per_channel:
            totals += sums[:3]
            count += strip.shape[0] * strip.shape[1]
        else:
            total += sum(sums)
            count += strip.size
        del strip
    _check_write_cancelled(should_cancel)
    if per_channel:
        return tuple(float(value / count) for value in totals)
    return total / count if count else float('nan')


def _exposure_gain_for_means(mean, target):
    def ratio(value, goal):
        return 1.0 if goal <= 1e-6 or value <= 1e-6 else goal / value

    if isinstance(mean, tuple) and isinstance(target, tuple):
        gains = tuple(ratio(value, goal) for value, goal in zip(mean, target))
        return gains[0] if gains[0] == gains[1] == gains[2] else gains
    if isinstance(mean, tuple):
        mean = sum(mean) / 3
    if isinstance(target, tuple):
        target = sum(target) / 3
    return ratio(mean, target)


def exposure_gains(frames, *, reference_index=0, match_rgb=False):
    """Whole-frame gains (scalar or B/G/R tuple) targeting reference_index."""
    if not len(frames):
        return []
    means = [_exposure_mean(frame, match_rgb=match_rgb) for frame in frames]
    target = means[reference_index]
    return [_exposure_gain_for_means(mean, target) for mean in means]


def _exposure_lut(gain_f, dtype, limit):
    """Precompute the integer transfer table used by repeated scalar gains."""
    codes = np.arange(65536 if dtype == np.uint16 else 256, dtype=np.float32)
    codes *= gain_f
    np.clip(codes, 0.0, limit, out=codes)
    return np.rint(codes).astype(dtype)


def apply_exposure_gain(frame, gain, *, copy=True, out=None, lut=None):
    """Apply one scalar gain or B/G/R gains, preserving dtype and alpha.

    ``out`` receives the result (same shape and dtype as ``frame``); ``lut`` may
    supply a precomputed ``_exposure_lut`` table for repeated scalar gains.
    """
    if frame is None:
        return frame
    if gain == 1.0:
        if out is None:
            return frame
        np.copyto(out, frame, casting='unsafe')
        return out
    if out is not None and (out.shape != frame.shape or out.dtype != frame.dtype):
        raise ValueError('out must match the frame shape and dtype')
    dtype = frame.dtype
    limit = 65535.0 if dtype == np.uint16 else 255.0
    if isinstance(gain, tuple):
        if out is not None and out.dtype == np.float32:
            dest = out
            np.copyto(dest, frame, casting='unsafe')
        else:
            dest = frame.astype(np.float32, copy=copy)
        color = dest[:, :, :3]
        gains = np.asarray(gain, dtype=np.float32)
        if (color.size >= 4096 and color.flags.c_contiguous and color.flags.writeable
                and gains.shape == (3,) and np.isfinite(gains).all()):
            cv2.multiply(color, (*map(float, gains), 0.0), dst=color)
        else:
            color *= gains
        np.clip(color, 0.0, limit, out=color)
        if dtype not in (np.uint8, np.uint16):
            return dest
        if out is None:
            return dest.astype(dtype)
        np.copyto(out, dest, casting='unsafe')
        return out
    gain_f = float(gain)
    if (frame.ndim in (2, 3) and frame.size > 0 and dtype in (np.uint8, np.uint16, np.float32)
            and math.isfinite(gain_f) and dtype.isnative):
        from core._native import load_native
        native = load_native()
        if native is not None and hasattr(native, 'of_apply_exposure_gain'):
            dest = out if out is not None else (
                frame if (not copy and dtype == np.float32) else np.empty(frame.shape, dtype=dtype))
            native.of_apply_exposure_gain(_ndarray_view(frame), _ndarray_view(dest), gain_f, 0, int(frame.shape[0]))
            return dest
        threshold = 4096 if dtype == np.uint8 else (131072 if dtype == np.uint16 else 262144)
        if frame.size >= threshold and (kernels := _load_image_kernels()) is not None:
            height = frame.shape[0]
            workers = kernels.worker_count(frame.size, height, 128, 4)
            if dtype in (np.uint8, np.uint16):
                lut = lut if lut is not None else _exposure_lut(gain_f, dtype, limit)
                dest = out if out is not None else np.empty(frame.shape, dtype=dtype)
                if frame.ndim == 3 and frame.shape[2] == 4:
                    fn, src, dst = kernels.apply_lut_bgra_rows, frame, dest
                elif frame.ndim == 2 or frame.flags.c_contiguous:
                    fn, src, dst = kernels.apply_lut_2d_rows, _2d_view(frame), _2d_view(dest)
                elif _is_bgr_rev(frame):
                    fn, src, dst = kernels.apply_lut_bgr_rev_rows, frame[..., ::-1], dest
                else:
                    fn, src, dst = kernels.apply_lut_3d_rows, frame, dest
                if kernels.run_image_bands(height, 128, fn, src, lut, dst, workers=workers) is not None:
                    return dest
                del dst, dest
            elif frame.ndim == 2 or frame.flags.c_contiguous or frame.shape[2] == 4:
                dest = out if out is not None else np.empty(frame.shape, dtype=np.float32)
                if frame.ndim == 3 and frame.shape[2] == 4:
                    fn, src, dst = kernels.scale_clip_f32_bgra_rows, frame, dest
                else:
                    fn, src, dst = kernels.scale_clip_f32_2d_rows, _2d_view(frame), _2d_view(dest)
                if kernels.run_image_bands(height, 128, fn, src, gain_f, limit, dst, workers=workers) is not None:
                    return dest
                del dst, dest
    if out is not None and out.dtype == np.float32:
        work = out
        np.copyto(work, frame, casting='unsafe')
    else:
        work = frame.astype(np.float32, copy=copy if out is None else True)
    target = work[:, :, :3] if (work.ndim == 3 and work.shape[2] == 4) else work
    target *= gain_f
    np.clip(target, 0.0, limit, out=target)
    if dtype not in (np.uint8, np.uint16):
        return work
    if out is None:
        return np.rint(work).astype(dtype)  # matches the _exposure_lut rounding
    np.copyto(out, np.rint(work).astype(dtype))
    return out
