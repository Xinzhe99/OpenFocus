"""The standard look of developed RAW photos: a tone curve and a small color matrix.

Plain RAW development leaves out the contrast and color that a camera gives its own
JPEG, so a stack looks flat beside it. RAW pixels stay plain while they are aligned,
fused and retouched, and carry the look as their ICC profile. It reaches the pixels
where they are shown or saved, once per picture instead of once per photo.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from functools import lru_cache
import os

from utils.image_utils import _Deferred
from utils.logging_setup import get_logger

# Resolved on first use, so starting OpenFocus does not load them.
cv2, np = _Deferred("cv2"), _Deferred("numpy")

logger = get_logger(__name__)

_MARKER = b"OpenFocus RAW look"
_CURVE_SIZE = 1024
_LINEAR_STEPS = 1 << 20
_BAND_ROWS = 128
_WORKERS = max(1, min(8, os.cpu_count() or 1))
# Measured between plain development and the camera's JPEG on 32 photos from eight days.
_TONE_IN = (0.0, 0.04, 0.08, 0.13, 0.19, 0.26, 0.34, 0.43, 0.53, 0.64, 0.76, 0.88, 1.0)
_TONE_OUT = (0.0, 0.0243, 0.0593, 0.1263, 0.2236, 0.3621, 0.5321, 0.6734, 0.7888, 0.8641, 0.9188, 0.9617, 1.0)
# Linear RGB to linear RGB. Each row sums to one, so grays stay gray and white stays white.
_MATRIX = ((0.9695, -0.0578, 0.0883), (0.0753, 0.7930, 0.1317), (0.0060, 0.1062, 0.8878))


def _tone_curve(values):
    """Join the measured points with a smooth curve that never turns back down."""
    x, y = np.asarray(_TONE_IN), np.asarray(_TONE_OUT)
    step = np.diff(x)
    slope = np.diff(y) / step
    before, after = 2 * step[1:] + step[:-1], step[1:] + 2 * step[:-1]
    tangent = np.concatenate((
        slope[:1], (before + after) / (before / slope[:-1] + after / slope[1:]), slope[-1:]))
    index = np.clip(np.searchsorted(x, values, side="right") - 1, 0, len(step) - 1)
    t, h = (values - x[index]) / step[index], step[index]
    return ((1 + 2 * t) * (1 - t) ** 2 * y[index] + t * (1 - t) ** 2 * h * tangent[index]
            + t * t * (3 - 2 * t) * y[index + 1] + t * t * (t - 1) * h * tangent[index + 1])


def _srgb_decode(values):
    return np.where(values <= 0.04045, values / 12.92, ((values + 0.055) / 1.055) ** 2.4)


def _srgb_encode(values):
    return np.where(values <= 0.0031308, values * 12.92, 1.055 * np.maximum(values, 0.0031308) ** (1 / 2.4) - 0.055)


@lru_cache(maxsize=3)
def _tables(bits):
    """Curve to linear light, linear light to sRGB, and the matrix for BGR pixels.

    A color engine approximates this for 16-bit pixels with a coarse 3D table, which is visibly off in
    saturated colors, and setting it up takes longer than converting one brush dab.
    """
    matrix = np.asarray(_MATRIX, np.float32)[::-1, ::-1].copy()
    if not bits:
        return None, None, matrix
    top = (1 << bits) - 1
    decode = _srgb_decode(_tone_curve(np.arange(top + 1) / top)).astype(np.float32)
    encode = np.rint(_srgb_encode(np.arange(_LINEAR_STEPS + 1) / _LINEAR_STEPS) * top).astype(np.dtype(f"u{bits // 8}"))
    return decode, encode, matrix


@lru_cache(maxsize=1)
def raw_look_profile() -> bytes:
    """The ICC profile of sRGB-developed RAW pixels that still need the look."""
    from core.raw_develop import _COLOR_SPACE_RGB_TO_XYZ, _build_matrix_icc_profile
    encoded = _tone_curve(np.linspace(0, 1, _CURVE_SIZE))
    linear = _srgb_decode(encoded)
    matrix = np.asarray(_COLOR_SPACE_RGB_TO_XYZ["srgb"]) @ np.asarray(_MATRIX)
    return _build_matrix_icc_profile(_MARKER.decode("ascii"), matrix, linear)


def is_raw_look(profile) -> bool:
    """Whether a profile is this look, including one saved by another version of it."""
    return isinstance(profile, (bytes, bytearray)) and bytes(profile[4:8]) == b"OFCS" and _MARKER in profile[:512]


def raw_source_profile(settings=None) -> bytes:
    """The profile for a photo developed with these RAW settings (the saved ones by default)."""
    from core.raw_develop import icc_profile_for_output_color, load_raw_develop_settings
    settings = load_raw_develop_settings() if settings is None else settings
    # Automatic brightening is a tone choice of its own, and the wide color spaces are for editing elsewhere.
    if settings.output_color == "srgb" and not settings.auto_bright:
        return raw_look_profile()
    return icc_profile_for_output_color(settings.output_color)


def finished_profile(profile) -> bytes:
    """The profile that describes pixels after ``finish_raw_look``."""
    if is_raw_look(profile):
        from utils.image_utils import srgb_icc_profile
        return srgb_icc_profile()
    return profile


def finish(image, profile, should_cancel=None):
    """``finish_raw_look`` together with the profile that then describes the pixels."""
    return finish_raw_look(image, profile, should_cancel=should_cancel), finished_profile(profile)


def finish_file(image, pages, page_specs, page_metadata, profile, should_cancel=None):
    """``finish`` for the arguments of an image writer: one picture, or TIFF pages."""
    if pages is not None:
        pages, page_specs, page_metadata = finish_raw_pages(pages, page_specs, page_metadata, profile, should_cancel)
    else:
        image = finish_raw_look(image, profile, should_cancel=should_cancel)
    return image, pages, page_specs, page_metadata, finished_profile(profile)


def _developed_photo(frame):
    """The RAW photo that is developed whenever this frame's pixels are read, or None for any other frame."""
    from core.fusion_color import FusionColorTransform
    from core.image_loader import is_raw_source
    from core.source_frames import ProcessedFrame, SourceFrame
    while isinstance(frame, ProcessedFrame):
        if isinstance(frame.processor, (FusionColorTransform, RawLook)):
            return None
        frame = frame.source
    raw = isinstance(frame, SourceFrame) and frame.linear_metadata is None and is_raw_source(frame.path)
    return frame if raw else None


def frame_look(frame) -> bytes:
    """The look that a RAW frame's full pixels still need, or nothing for any other picture."""
    photo = _developed_photo(frame)
    profile = b"" if photo is None else raw_source_profile(photo._raw_develop_override)
    return profile if is_raw_look(profile) else b""


def _keeps_pixels(frame):
    """Whether a frame's pixels come from a developed photo that was kept, whatever the RAW settings are now."""
    from core.source_frames import ProcessedFrame, RetainedFrame
    while isinstance(frame, ProcessedFrame) and not isinstance(frame, RetainedFrame):
        frame = frame.source
    return isinstance(frame, RetainedFrame)


def current_profiles(frames, profiles, settings=None) -> list[bytes]:
    """Saved profiles of a stack, renewed for RAW photos: their pixels follow the RAW settings
    of now, or those pinned to the frame, and not the ones from when the list was made."""
    profiles, photos = list(profiles), [None if _keeps_pixels(frame) else _developed_photo(frame) for frame in frames]
    if len(photos) != len(profiles) or not any(photo is not None for photo in photos):
        return profiles
    common = raw_source_profile(settings)
    return [old if photo is None else raw_source_profile(photo._raw_develop_override) if photo._raw_develop_override else common
            for photo, old in zip(photos, profiles)]


@dataclass(frozen=True)
class RawLook:
    """Frame processor that applies the look when an exporter reads the pixels."""
    profile: bytes

    def __call__(self, pixels, *, should_cancel=None):
        return finish_raw_look(pixels, self.profile, should_cancel=should_cancel)


def finish_frame(frame, profile):
    """A frame whose full pixels arrive with the look applied; other frames are returned as they are."""
    if not is_raw_look(profile) or not hasattr(frame, "dtype"):
        return frame
    from core.source_frames import process_frame
    dtype = np.dtype(np.float32) if frame.dtype.kind == "f" else frame.dtype
    band = _WORKERS * _BAND_ROWS * int(np.prod(frame.shape[1:])) * dtype.itemsize
    return process_frame(frame, RawLook(bytes(profile)), dtype=dtype, store_source=False, scratch_bytes=band)


def finish_layers(image, context, profile):
    """A result and its source frames as sRGB, for files that store both."""
    if not is_raw_look(profile):
        return image, context, profile
    if context is not None:
        from dataclasses import replace
        frames = tuple(replace(frame, image=finish_frame(frame.image, profile)) for frame in context.frames)
        context = replace(context, frames=frames, icc_profile=finished_profile(profile))
    return finish_frame(image, profile), context, finished_profile(profile)


def pixel_look(frame, profile) -> bytes:
    """The look a frame still needs; pixels that are kept rely on the profile beside them."""
    if isinstance(frame, np.ndarray) or (_keeps_pixels(frame) and _developed_photo(frame) is not None):
        return profile if is_raw_look(profile) else b""
    return frame_look(frame)


def preview_profile(frame, profile, is_display=True) -> bytes:
    """The profile of a frame's preview: the camera's own JPEG already looks finished."""
    from core.raw_preview_match import embedded_raw_source
    return finished_profile(profile) if is_display and is_raw_look(profile) and embedded_raw_source(frame) is not None else profile


def finish_preview(frame, image):
    """Give a RAW frame's preview the look, unless it is the camera's own JPEG."""
    return finish_raw_look(image, preview_profile(frame, frame_look(frame)))


def display_capture(pixels, is_display, metadata, frame=None, profile=b""):
    """A preview's pixels as finished 8-bit sRGB."""
    from utils.image_utils import to_display_uint8
    if metadata is None:
        pixels = finish_raw_look(pixels, preview_profile(frame, profile))
    elif not is_display:
        from utils.linear_dng import develop_linear
        pixels = develop_linear(pixels, metadata)
    return to_display_uint8(pixels)


def shown_profile(profile, managed) -> bytes:
    """The profile to display with; the look belongs to the picture, so it stays when color management is off."""
    return profile if managed or is_raw_look(profile) else b""


def unwrap_look(frame):
    """The frame behind ``finish_frame``, and the look that its pixels then still need."""
    from core.source_frames import ProcessedFrame
    wrapped = isinstance(frame, ProcessedFrame) and isinstance(frame.processor, RawLook)
    return (frame.source, frame.processor.profile) if wrapped else (frame, b"")


def finish_raw_pages(pages, page_specs, page_metadata, profile, should_cancel=None):
    """Apply ``finish_raw_look`` to TIFF pages one at a time, with their own or a common profile."""
    metadata = None if page_metadata is None else tuple(page_metadata)
    profiles = None if metadata is None else [entry for _, entry in metadata]
    if not any(map(is_raw_look, (profile,) if profiles is None else profiles)):
        return pages, page_specs, metadata
    if page_specs is None and isinstance(pages, (list, tuple)):
        page_specs = [(page.shape, page.dtype) for page in pages]

    def finished():
        for index, page in enumerate(pages):
            own = profile if profiles is None else profiles[index] if index < len(profiles) else b""
            yield finish_raw_look(page, own, should_cancel=should_cancel)
    if metadata is not None:
        metadata = tuple((exif, finished_profile(entry)) for exif, entry in metadata)
    return finished(), page_specs, metadata


def finish_raw_look(image, profile, *, should_cancel=None):
    """Return sRGB pixels with the look applied; pixels with any other profile are returned as they are."""
    if (not is_raw_look(profile) or not isinstance(image, np.ndarray) or not image.size
            or image.ndim != 3 or image.shape[2] not in (3, 4)):
        return image
    from core.frame_storage import create_transient_frame

    floating = image.dtype.kind == "f"
    if not floating and image.dtype not in (np.uint8, np.uint16):
        return image
    dtype = np.dtype(np.float32) if floating else image.dtype
    decode, encode, matrix = _tables(8 * dtype.itemsize if not floating else 0)
    output = create_transient_frame(image.shape, dtype)

    def convert(top):
        if should_cancel is not None and should_cancel():
            from core.registration import RegistrationCancelled
            raise RegistrationCancelled()
        band, target = image[top:top + _BAND_ROWS], output[top:top + _BAND_ROWS]
        color = np.ascontiguousarray(band[..., :3])
        linear = (_srgb_decode(_tone_curve(np.clip(color, 0, 1))).astype(np.float32) if floating
                  else decode[color])
        linear = np.clip(cv2.transform(linear, matrix), 0, 1)
        if floating:
            target[..., :3] = _srgb_encode(linear)
        else:
            target[..., :3] = encode[(linear * _LINEAR_STEPS + 0.5).astype(np.int32)]
        if image.shape[2] == 4:
            target[..., 3] = band[..., 3]

    rows = range(0, image.shape[0], _BAND_ROWS)
    if len(rows) < 4:
        for top in rows:
            convert(top)
        return output
    with ThreadPoolExecutor(_WORKERS, thread_name_prefix="openfocus-look") as pool:
        for _ in pool.map(convert, rows):
            pass
    return output


def finish_bgr8(data, width, height, profile):
    """Apply ``finish_raw_look`` to packed 8-bit BGR bytes."""
    if not is_raw_look(profile):
        return data
    pixels = np.frombuffer(data, np.uint8, width * height * 3).reshape(height, width, 3)
    return finish_raw_look(pixels, profile).tobytes()
