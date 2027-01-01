"""Source coverage in registered frame coordinates, independent of pixel values."""
from dataclasses import dataclass
from functools import partial
from sys import float_info

import cv2
import numpy as np


_PARAMETER_COUNTS = {'crop': 2, 'projective': 9, 'openfocus': 8, 'translation': 2}


@dataclass(frozen=True)
class SourceCoverage:
    """Inverse steps from the registered frame through each sampled source domain."""

    steps: tuple

    @classmethod
    def from_frame(cls, frame):
        from core.source_frames import (
            PreparedFrame, ProcessedFrame, SourceFrame, _crop_pixels, _fits_region,
            _match_alignment_processor,
        )

        steps = []
        has_warp = False
        while isinstance(frame, ProcessedFrame):
            source, processor = frame.source, frame.processor
            height, width = source.shape[:2]
            if (warp := _match_alignment_processor(processor)) is not None:
                has_warp = True
                kind, transform, interpolation, _ = warp
                if kind == 'perspective':
                    matrix = np.asarray(transform.matrix, dtype=transform.matrix_dtype).astype(np.float64).reshape(3, 3)
                    _, inverse = cv2.invert(matrix)
                    steps.append(('projective', width, height, tuple(map(float, inverse.flat))))
                elif not transform.is_identity:
                    if kind == 'translation':
                        steps.append(('translation', width, height, (transform.dx, transform.dy)))
                    elif interpolation is None:
                        steps.append(('openfocus', width, height, transform.f8))
                    else:
                        inverse = transform.inverse_matrix
                        steps.append(('projective', width, height, tuple(map(float, inverse.flat))))
            elif isinstance(processor, partial) and processor.func is _crop_pixels:
                kw = processor.keywords
                if not _fits_region(source.shape, kw['x'], kw['y'], kw['width'], kw['height']):
                    return None
                steps.append(('crop', width, height, (kw['x'], kw['y'])))
            elif frame.shape[:2] != source.shape[:2]:
                return None
            if isinstance(frame, PreparedFrame):
                break
            frame = source
        if has_warp:
            return cls(tuple(steps))
        if isinstance(frame, SourceFrame):
            return cls(())
        return None

    def to_record(self):
        return [[kind, width, height, list(parameters)] for kind, width, height, parameters in self.steps]

    @classmethod
    def from_record(cls, record):
        if record is None:
            return None
        if not isinstance(record, list):
            raise ValueError('Invalid retouch source coverage')
        steps = []
        for step in record:
            if not isinstance(step, list) or len(step) != 4:
                raise ValueError('Invalid retouch source coverage step')
            kind, width, height, parameters = step
            if (not isinstance(kind, str) or kind not in _PARAMETER_COUNTS
                    or any(type(size) is not int or not 0 < size <= 2**31 - 1 for size in (width, height))
                    or not isinstance(parameters, list) or len(parameters) != _PARAMETER_COUNTS[kind]
                    or any(type(value) not in (int, float) or not -float_info.max <= value <= float_info.max
                           for value in parameters)):
                raise ValueError('Invalid retouch source coverage step')
            steps.append((kind, width, height, tuple(parameters)))
        return cls(tuple(steps))

    def _valid(self, x, y, *, corners=False):
        valid = True
        for kind, width, height, parameters in self.steps:
            if kind == 'crop':
                dx, dy = parameters
                x, y = x + dx, y + dy
                continue
            if kind == 'projective':
                a, b, c, d, e, f, g, h, i = parameters
                with np.errstate(divide='ignore', invalid='ignore', over='ignore'):
                    denominator = g * x + h * y + i
                    if corners and not ((denominator > 0).all() or (denominator < 0).all()):
                        return False
                    x, y = (a * x + b * y + c) / denominator, (d * x + e * y + f) / denominator
                # OpenCV pixel centers are integers and the raster extends half a pixel past them.
                left = -0.5
            elif kind == 'translation':
                dx, dy = parameters
                x, y = np.asarray(x, np.float32) - np.float32(dx), np.asarray(y, np.float32) - np.float32(dy)
                left = 0
            else:
                from core.openfocus_alignment import gpu_params, map_coords
                x, y = map_coords(gpu_params(parameters), np.asarray(x, np.float32), np.asarray(y, np.float32))
                left = 0
            valid = valid & (x >= left) & (x < width + left) & (y >= left) & (y < height + left)
        return valid

    def valid_at(self, x, y):
        return bool(self._valid(np.float64(x), np.float64(y)))

    def area(self, rows, columns):
        """Which pixels of one area the photo covers."""
        x, y = np.arange(columns.start, columns.stop, dtype=np.float64), np.arange(rows.start, rows.stop, dtype=np.float64)
        return np.broadcast_to(self._valid(x, y[:, None]), (len(y), len(x)))

    def mask(self, frame_shape, display_shape, *, should_cancel=None):
        """Evaluate at native or display pixel centers with bounded row workspace."""
        from core.registration import _check_cancel

        _check_cancel(should_cancel)
        if not self.steps:
            return None
        height, width = display_shape[:2]
        sx, sy = frame_shape[1] / width, frame_shape[0] / height
        ox, oy = (sx - 1) / 2, (sy - 1) / 2
        # Each projective map has extrema at the corners while its divisor keeps its sign.
        # Native OpenFocus maps use float32 arithmetic, so use this shortcut only for
        # a single sampler when one of those maps is involved.
        kinds = [kind for kind, *_ in self.steps if kind != 'crop']
        if len(kinds) <= 1 or all(kind == 'projective' for kind in kinds):
            x = np.array([ox, (width - 1) * sx + ox])
            y = np.array([oy, (height - 1) * sy + oy])[:, None]
            if np.all(self._valid(x, y, corners=True)):
                return None
        kinds_code = {'crop': 0, 'projective': 1, 'translation': 2}
        native = (_native_coverage_mask()
                  if all(step[0] in kinds_code for step in self.steps) else None)
        if native is not None:
            step_kinds = np.array([kinds_code[step[0]] for step in self.steps], np.int32)
            step_dims = np.array([d for step in self.steps for d in step[1:3]], np.int32)
            packed = []
            for _kind, _w, _h, parameters in self.steps:
                params = list(parameters) + [0.0] * (9 - len(parameters))
                packed.extend(params)
            step_params = np.asarray(packed, np.float64)
            out = np.empty((height, width), dtype=np.uint8)
            flat = out.ravel()
            for start in range(0, height, 256):
                _check_cancel(should_cancel)
                stop = min(start + 256, height)
                rc = native(start, stop, width, sx, ox, sy, oy,
                            step_kinds, step_dims, step_params,
                            flat[start * width:], 0)
                if rc != 0:
                    native = None
                    break
            if native is not None:
                mask = out.view(np.bool_)
                _check_cancel(should_cancel)
                return None if mask.all() else mask
        mask = np.empty((height, width), dtype=np.bool_)
        x = np.arange(width, dtype=np.float64) * sx + ox
        for start in range(0, height, 64):
            _check_cancel(should_cancel)
            stop = min(start + 64, height)
            y = (np.arange(start, stop, dtype=np.float64) * sy + oy)[:, None]
            mask[start:stop] = self._valid(x, y)
        _check_cancel(should_cancel)
        return None if mask.all() else mask


def _native_coverage_mask():
    """Return the native mask kernel when the extension is available."""
    try:
        from core._native import load_native
        native = load_native()
    except (ImportError, OSError, RuntimeError, AttributeError):
        return None
    if native is None:
        return None
    return getattr(native, 'of_source_coverage_mask_u8', None)
