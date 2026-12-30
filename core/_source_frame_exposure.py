"""Frame normalization, exposure gain/LUT matching, and transparent-stack cropping."""
from contextlib import nullcontext
from dataclasses import dataclass
from functools import partial
import math

import numpy as np


def _normalize_frame(image, *, should_cancel, gain=1.0):
    from core import source_frames as _sf
    from core.frame_storage import create_transient_frame
    from utils.image_utils import apply_exposure_gain
    output = create_transient_frame(image.shape, np.float32)
    native = None
    try:
        from core._native import load_native
        native = load_native()
    except (ImportError, OSError, RuntimeError, AttributeError, ValueError, TypeError):
        pass
    if native is not None and hasattr(native, "of_exposure_normalize_gain") and image.flags.c_contiguous and output.flags.c_contiguous:
        gains = gain if isinstance(gain, tuple) else (gain, gain, gain)
        clamp_max = 255.0
        for y in range(0, image.shape[0], 128):
            _sf._check_resolution_cancel(should_cancel)
            native.of_exposure_normalize_gain(image[y:y + 128], output[y:y + 128], *map(float, gains),
                                              255.0 / 65535.0 if image.dtype == np.uint16 else 1.0,
                                              clamp_max, 1.0, False, 0)
        return output
    for y in range(0, image.shape[0], 128):
        _sf._check_resolution_cancel(should_cancel)
        pixels, strip = image[y:y + 128], output[y:y + 128]
        if image.dtype == np.uint16:
            np.multiply(pixels, np.float32(255.0 / 65535.0), out=strip, dtype=np.float32)
        else:
            np.copyto(strip, pixels, casting='unsafe')
        if (adjusted := apply_exposure_gain(strip, gain, copy=False)) is not strip:
            strip[:] = adjusted
    return output


def normalize_frames(frames, should_cancel=None):
    from core import source_frames as _sf
    if not any(frame.dtype == np.uint16 for frame in frames):
        return list(frames)
    normalize = partial(_normalize_frame, should_cancel=should_cancel)
    return [
        frame if frame.dtype == np.float32 else _sf.process_frame(
            frame, normalize, dtype=np.float32, should_cancel=should_cancel, store_source=False,
            scratch_bytes=frame.size * 4 + min(frame.shape[0], 128) * math.prod(frame.shape[1:]) * 4)
        for frame in frames
    ]


@dataclass(eq=False)
class _ExposureGain:
    gain: float | tuple[float, float, float] | None
    target: float | tuple[float, float, float] | None
    should_cancel: object
    normalize: bool = False

    def __call__(self, image):
        return self._apply(image, self.should_cancel)

    def _apply(self, image, should_cancel, *, mapped=False):
        from core import source_frames as _sf
        from core.frame_storage import create_frame, create_transient_frame, frame_region
        from utils.image_utils import _exposure_gain_for_means, _exposure_mean, apply_exposure_gain
        if self.gain is None:
            mean = _exposure_mean(image, should_cancel, normalize_uint16=True, match_rgb=isinstance(self.target, tuple))
            self.gain = _exposure_gain_for_means(mean, self.target)
        if self.normalize:
            return _normalize_frame(image, should_cancel=should_cancel, gain=self.gain)
        if self.gain == 1.0:
            return image
        output = (create_frame if mapped else create_transient_frame)(image.shape, image.dtype)
        with (frame_region(output, write=True) if mapped else nullcontext(output)) as destination:
            if self.target is not None and _uses_exposure_table(image.shape, image.dtype):
                _match_through_table(image, self.gain, destination, should_cancel)
            else:
                for y in range(0, image.shape[0], 128):
                    _sf._check_resolution_cancel(should_cancel)
                    band = slice(y, y + 128)
                    if self.target is not None:
                        _matched_strip(image[band], self.gain, out=destination[band])
                    else:
                        apply_exposure_gain(image[band], self.gain, out=destination[band])
        return output

    def can_preview(self, is_display, linear_metadata):
        return self.gain is not None and (self.gain == 1 or not is_display or linear_metadata is None)

    def preview(self, image, is_display, linear_metadata):
        if not self.can_preview(is_display, linear_metadata):
            return None
        if self.gain == 1:
            return image
        from utils.image_utils import apply_exposure_gain
        return (_matched_strip if self.target is not None else apply_exposure_gain)(image, self.gain)


def exposure_frames(frames, gains, should_cancel=None, *, normalize=False):
    from core import source_frames as _sf
    result = []
    for frame, gain in zip(frames, gains):
        convert = normalize and frame.dtype != np.float32
        if gain == 1.0 and not convert:
            result.append(frame)
            continue
        strip = min(frame.shape[0], 128) * math.prod(frame.shape[1:])
        dtype, workspace = ((np.float32, frame.size * 4 + strip * 4) if convert
                            else (frame.dtype, frame.nbytes + strip * (4 + frame.dtype.itemsize)))
        result.append(_sf.process_frame(frame, _ExposureGain(gain, None, should_cancel, normalize=convert),
                                        dtype=dtype, should_cancel=should_cancel, store_source=False, scratch_bytes=workspace))
    return result


def _matched_strip(strip, gain, *, out=None):
    from utils.image_utils import apply_exposure_gain, normalize_fuse_input, quantize_fuse_output
    native = None
    try:
        from core._native import load_native
        native = load_native()
    except (ImportError, OSError, RuntimeError, AttributeError, ValueError, TypeError):
        pass
    direct = (out is not None and out.shape == strip.shape and out.dtype == strip.dtype
              and out.flags.c_contiguous)
    tuple_gain = isinstance(gain, tuple)
    gains = gain if tuple_gain else (gain, gain, gain)
    native_ok = (
        native is not None
        and strip.flags.c_contiguous
        and strip.ndim in (2, 3)
        and (strip.ndim == 2 or strip.shape[2] in (1, 3, 4))
        and len(gains) == 3
        and all(math.isfinite(float(g)) for g in gains)
    )
    if (native_ok and hasattr(native, "of_exposure_matched_rows")
            and strip.size > 0 and (out is None or direct)):
        if strip.dtype in (np.uint8, np.uint16) and strip.shape[0] <= 128:
            adjusted = out if direct else np.empty(strip.shape, dtype=strip.dtype)
            native.of_exposure_matched_rows(strip, adjusted, 0, int(strip.shape[0]), *map(float, gains))
            return adjusted
        if strip.dtype == np.float32 and not tuple_gain and gain != 1.0:
            adjusted = out if direct else np.empty(strip.shape, dtype=strip.dtype)
            g = float(gain)
            native.of_exposure_matched_rows(strip, adjusted, 0, int(strip.shape[0]), g, g, g)
            return adjusted
    if (native_ok and hasattr(native, "of_exposure_normalize_gain")
            and strip.dtype in (np.uint8, np.uint16)):
        adjusted = out if direct else np.empty(strip.shape, dtype=strip.dtype)
        is_16 = strip.dtype == np.uint16
        native.of_exposure_normalize_gain(
            strip, adjusted, *map(float, gains),
             (255.0 / 65535.0) if is_16 else 1.0,
             255.0, (65535.0 / 255.0) if is_16 else 1.0, True, 0)
        if out is not None and adjusted is not out:
            np.copyto(out, adjusted)
            return out
        return adjusted
    if strip.dtype == np.uint8:
        # Truncating a gain just below one darkens every nonzero sample.
        adjusted = apply_exposure_gain(strip.astype(np.float32), gain, copy=False)
        np.rint(adjusted, out=adjusted)
        adjusted = adjusted.astype(np.uint8)
    elif strip.dtype == np.uint16:
        normalized, _ = normalize_fuse_input([strip])
        adjusted = apply_exposure_gain(normalized[0], gain)
        del normalized
        adjusted = quantize_fuse_output(adjusted, True)
    else:
        adjusted = apply_exposure_gain(strip, gain)
    if out is not None:
        np.copyto(out, adjusted)
        return out
    return adjusted


_EXPOSURE_TABLE_MIN_RATIO = 4


def _exposure_table_entries(shape, dtype):
    return (np.iinfo(dtype).max + 1) * (shape[2] if len(shape) == 3 else 1)


def _uses_exposure_table(shape, dtype):
    dtype = np.dtype(dtype)
    return dtype in (np.uint8, np.uint16) and len(shape) in (2, 3) and math.prod(shape) >= _EXPOSURE_TABLE_MIN_RATIO * _exposure_table_entries(shape, dtype)


def _exposure_table(gain, dtype, shape):
    codes = np.arange(np.iinfo(dtype).max + 1, dtype=dtype)
    ramp = codes[None, :] if len(shape) == 2 else np.repeat(codes[None, :, None], shape[2], axis=2)
    return np.ascontiguousarray(np.asarray(_matched_strip(ramp, gain))[0].reshape(codes.size, -1))


def _match_through_table(image, gain, output, should_cancel):
    from core import source_frames as _sf
    from core.openfocus_alignment import _run_row_bands
    from core.registration import _warp_thread_budget
    from fusion_methods._openfocus_execution import cancellation_check, run_bands, uses_rows
    from fusion_methods._openfocus_kernels import table_rows
    if image.ndim == 3 and image.shape[2] == 3 and not isinstance(gain, tuple) and image.flags.c_contiguous and output.flags.c_contiguous:
        image, output = image.reshape(image.shape[0], -1), output.reshape(output.shape[0], -1)
    table = _exposure_table(gain, image.dtype, image.shape)
    workers = 1 if uses_rows() else _warp_thread_budget()
    if workers > 1:
        _run_row_bands(image.shape[0], 128, cancellation_check(lambda: _sf._check_resolution_cancel(should_cancel)),
                       table_rows, image, table, output, parallel_pixels=image.shape[0] * image.shape[1], workers=workers)
        return
    run_bands(image.shape[0], 128, lambda start, stop: (_sf._check_resolution_cancel(should_cancel), table_rows(image, table, output, start, stop)))


def _exposure_workspace_bytes(frame):
    dtype = np.dtype(frame.dtype)
    strip = min(frame.shape[0], 128) * math.prod(frame.shape[1:]) * (12 if dtype == np.uint16 else 4 + dtype.itemsize)
    return max(strip, _exposure_table_entries(frame.shape, dtype) * 16) if _uses_exposure_table(frame.shape, dtype) else strip


def match_exposure_frames(frames, should_cancel=None, *, reference_index=0, match_rgb=False, target=None, store_source=True):
    from core import source_frames as _sf
    from core.frame_resolution_cache import within_retention_limit
    from core.frame_storage import frame_region
    from utils.image_utils import _exposure_mean
    reference = frames[reference_index]
    if target is None:
        with frame_region(_sf.resolve_frame(reference, should_cancel=should_cancel)) as pixels:
            target = _exposure_mean(pixels, should_cancel, normalize_uint16=True, match_rgb=match_rgb)
    store_sources = store_source and within_retention_limit(frames)
    return [
        _sf.process_frame(frame, _ExposureGain(1.0 if frame is reference else None, target, should_cancel),
                          store_source=store_sources, should_cancel=should_cancel,
                          scratch_bytes=frame.nbytes + _exposure_workspace_bytes(frame))
        for frame in frames
    ]


def reported_gains(frames):
    """The factors that ``match_exposure_frames`` wrappers measured while they were rendered, if all of them did."""
    gains = tuple(getattr(getattr(frame, 'processor', None), 'gain', None) for frame in frames or ())
    return gains if gains and None not in gains else None


def match_align_only_exposure(frames, should_cancel=None, *, exposure_match=True,
                              exposure_match_rgb=False, exposure_reference_index=None):
    """Match exposure for align-only output without rewriting registered pixels."""
    if not exposure_match or frames is None or len(frames) < 2:
        return frames
    reference = 0 if exposure_reference_index is None else exposure_reference_index
    if not isinstance(reference, int) or isinstance(reference, bool) or not 0 <= reference < len(frames):
        raise ValueError('Exposure reference index is outside the input stack')
    from utils.logging_setup import log_action

    log_action('align_only_exposure_match', frames=len(frames), reference=reference,
               match_rgb=bool(exposure_match_rgb))
    return match_exposure_frames(frames, should_cancel, reference_index=reference,
                                 match_rgb=bool(exposure_match_rgb))


def crop_transparent_frames(frames, should_cancel=None):
    from core import source_frames as _sf
    from core.transparency import crop_transparent_stack
    if not any(frame.ndim == 3 and frame.shape[2] == 4 for frame in frames):
        return frames, None
    first = _sf.resolve_frame(frames[0])
    _, region = crop_transparent_stack([first], should_cancel)
    shape, dtype, y0, y1, x0, x1, _ = region
    alpha = _sf.store_frame(first[:, :, 3])
    del first
    msg = 'Transparent PNG frames must have identical dimensions, bit depths and alpha masks'
    for frame in frames[1:]:
        _sf._check_resolution_cancel(should_cancel)
        if frame.shape != shape or frame.dtype != dtype:
            raise ValueError(msg)
        image = _sf.resolve_frame(frame)
        for y in range(0, shape[0], 256):
            _sf._check_resolution_cancel(should_cancel)
            if not np.array_equal(image[y:y + 256, :, 3], alpha[y:y + 256]):
                raise ValueError(msg)
        del image
    return [_sf.crop_frame(frame, x0, y0, x1 - x0, y1 - y0, channels=3, should_cancel=should_cancel) for frame in frames], region
