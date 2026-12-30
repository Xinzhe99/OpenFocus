"""DNG opcode-list validation and strip-bounded GainMap application."""
from dataclasses import dataclass
import struct

import numpy as np

OPCODE_LIST1_TAG = 51008
OPCODE_LIST2_TAG = 51009
OPCODE_LIST3_TAG = 51022
OPCODE_FLAG_OPTIONAL = 1
OPCODE_GAIN_MAP = 9

_OPCODE_HEADER = struct.Struct('>IIII')
_GAIN_MAP_HEADER = struct.Struct('>10I4dI')
_GAIN_STRIP_ROWS = 128


@dataclass(frozen=True)
class DngOpcode:
    opcode_id: int
    version: int
    flags: int
    payload: bytes

    @property
    def optional(self) -> bool:
        return bool(self.flags & OPCODE_FLAG_OPTIONAL)


@dataclass(frozen=True)
class GainMapOpcode:
    top: int
    left: int
    bottom: int
    right: int
    plane: int
    planes: int
    row_pitch: int
    col_pitch: int
    map_points_v: int
    map_points_h: int
    map_spacing_v: float
    map_spacing_h: float
    map_origin_v: float
    map_origin_h: float
    map_planes: int
    gains: np.ndarray


def _opcode_error(tag_code: int) -> ValueError:
    return ValueError(f"Unsupported DNG: raw processing opcode list (tag {tag_code})")


def parse_opcode_list(raw, *, tag_code: int) -> tuple[DngOpcode, ...]:
    """Parse one big-endian DNG opcode list and reject malformed framing."""
    try:
        if isinstance(raw, np.ndarray):
            arr = raw if raw.dtype == np.uint8 else raw.astype(np.uint8)
            data = np.ascontiguousarray(arr).reshape(-1).tobytes()
        elif isinstance(raw, (bytes, bytearray, memoryview)):
            data = bytes(raw)
        else:
            data = bytes(raw)
    except (TypeError, ValueError, OverflowError) as exc:
        raise _opcode_error(tag_code) from exc
    if len(data) < 4:
        raise _opcode_error(tag_code)
    count = struct.unpack_from('>I', data, 0)[0]
    if count > (len(data) - 4) // _OPCODE_HEADER.size:
        raise _opcode_error(tag_code)
    offset = 4
    opcodes = []
    for _ in range(count):
        if offset + _OPCODE_HEADER.size > len(data):
            raise _opcode_error(tag_code)
        opcode_id, version, flags, param_bytes = _OPCODE_HEADER.unpack_from(data, offset)
        offset += _OPCODE_HEADER.size
        if param_bytes > len(data) - offset:
            raise _opcode_error(tag_code)
        payload = data[offset:offset + param_bytes]
        offset += param_bytes
        opcodes.append(DngOpcode(int(opcode_id), int(version), int(flags), payload))
    if offset != len(data):
        raise _opcode_error(tag_code)
    return tuple(opcodes)


def parse_gain_map(payload: bytes) -> GainMapOpcode:
    """Parse and validate a DNG 1.3+ GainMap (opcode id 9) payload."""
    if len(payload) < _GAIN_MAP_HEADER.size:
        raise ValueError("Truncated DNG GainMap header")
    (top, left, bottom, right, plane, planes, row_pitch, col_pitch,
     map_points_v, map_points_h, spacing_v, spacing_h, origin_v, origin_h,
     map_planes) = _GAIN_MAP_HEADER.unpack_from(payload, 0)
    if (bottom <= top or right <= left or planes < 1 or row_pitch < 1
            or col_pitch < 1 or map_points_v < 1 or map_points_h < 1 or map_planes < 1
            or (map_planes != 1 and map_planes != planes)):
        raise ValueError("Invalid DNG GainMap dimensions")
    if not all(np.isfinite(v) for v in (spacing_v, spacing_h, origin_v, origin_h)):
        raise ValueError("Non-finite DNG GainMap spacing or origin")
    if map_points_v > 1 and not spacing_v > 0:
        raise ValueError("Invalid DNG GainMap vertical spacing")
    if map_points_h > 1 and not spacing_h > 0:
        raise ValueError("Invalid DNG GainMap horizontal spacing")
    if spacing_v < 0 or spacing_h < 0:
        raise ValueError("Negative DNG GainMap spacing")
    gain_count = map_points_v * map_points_h * map_planes
    expected = _GAIN_MAP_HEADER.size + gain_count * 4
    if len(payload) != expected:
        raise ValueError("Invalid DNG GainMap payload length")
    gains = np.frombuffer(payload, dtype='>f4', offset=_GAIN_MAP_HEADER.size,
                          count=gain_count).astype(np.float32)
    gains = gains.reshape(map_points_v, map_points_h, map_planes)
    if not np.isfinite(gains).all() or np.any(gains <= 0):
        raise ValueError("Invalid DNG GainMap gain values")
    return GainMapOpcode(
        int(top), int(left), int(bottom), int(right), int(plane), int(planes),
        int(row_pitch), int(col_pitch), int(map_points_v), int(map_points_h),
        float(spacing_v), float(spacing_h), float(origin_v), float(origin_h),
        int(map_planes), gains,
    )


def validate_and_extract_opcodes(pages) -> tuple[GainMapOpcode, ...]:
    """Accept optional/known opcodes and reject required unknown or malformed ones."""
    gain_maps = []
    for page in pages:
        tags = getattr(page, 'tags', None)
        if tags is None:
            continue
        for tag_code in (OPCODE_LIST1_TAG, OPCODE_LIST2_TAG, OPCODE_LIST3_TAG):
            if tag_code not in tags:
                continue
            opcodes = parse_opcode_list(tags[tag_code].value, tag_code=tag_code)
            for opcode in opcodes:
                if tag_code == OPCODE_LIST2_TAG and opcode.opcode_id == OPCODE_GAIN_MAP:
                    try:
                        gain_maps.append(parse_gain_map(opcode.payload))
                    except (ValueError, struct.error) as exc:
                        if opcode.optional:
                            continue
                        raise _opcode_error(tag_code) from exc
                elif opcode.optional:
                    continue
                else:
                    raise _opcode_error(tag_code)
    return tuple(gain_maps)


def _snap_coordinates(values):
    rounded = np.rint(values)
    return np.where(np.abs(values - rounded) <= 1e-6, rounded, values)


def _axis_weights(coords, start, end, origin, spacing, points):
    mask = (coords >= start - 1e-6) & (coords < end - 1e-6)
    u = np.clip((coords - start) / float(end - start), 0.0, 1.0)
    if points > 1:
        grid = np.clip((u - origin) / spacing, 0.0, float(points - 1))
        low = np.floor(grid).astype(np.intp)
        frac = (grid - low).astype(np.float32)
        high = np.minimum(low + 1, points - 1)
    else:
        low = np.zeros(coords.shape, dtype=np.intp)
        high = low
        frac = np.zeros(coords.shape, dtype=np.float32)
    return mask, low, high, frac


def _sample_gain_tile(gm: GainMapOpcode, map_plane: int, row_axis, col_axis,
                      swap_rows_cols: bool) -> tuple[np.ndarray, np.ndarray]:
    grid = gm.gains[:, :, map_plane]
    if not swap_rows_cols:
        mask_y, y0, y1, fy = _axis_weights(
            row_axis, gm.top, gm.bottom, gm.map_origin_v, gm.map_spacing_v, gm.map_points_v)
        mask_x, x0, x1, fx = _axis_weights(
            col_axis, gm.left, gm.right, gm.map_origin_h, gm.map_spacing_h, gm.map_points_h)
        rows = grid[y0, :] * (1.0 - fy)[:, None] + grid[y1, :] * fy[:, None]
        tile = rows[:, x0] * (1.0 - fx)[None, :] + rows[:, x1] * fx[None, :]
        mask = mask_y[:, None] & mask_x[None, :]
        return tile.astype(np.float32, copy=False), mask
    mask_x, x0, x1, fx = _axis_weights(
        row_axis, gm.left, gm.right, gm.map_origin_h, gm.map_spacing_h, gm.map_points_h)
    mask_y, y0, y1, fy = _axis_weights(
        col_axis, gm.top, gm.bottom, gm.map_origin_v, gm.map_spacing_v, gm.map_points_v)
    rows = grid[y0, :] * (1.0 - fy)[:, None] + grid[y1, :] * fy[:, None]
    tile = (rows[:, x0] * (1.0 - fx)[None, :] + rows[:, x1] * fx[None, :]).T
    mask = mask_x[:, None] & mask_y[None, :]
    return tile.astype(np.float32, copy=False), mask


# CFAPattern codes: 0 R, 1 G, 2 B, 3 Cyan, 4 Magenta, 5 Yellow, 6 White.
_CFA_RGB_TARGETS = ((0,), (1,), (2,), (1, 2), (0, 2), (0, 1), (0, 1, 2))


def _targets_by_channel(
    gain_maps: tuple[GainMapOpcode, ...],
    cfa_pattern: np.ndarray | None,
    is_bgr: bool,
    monochrome: bool = False,
):
    """Build RGB-color targets; CFA maps average per color, LinearRaw maps compose."""
    targets = {0: [], 1: [], 2: []}
    if monochrome:
        for gm in gain_maps:
            if gm.plane <= 0 < gm.plane + gm.planes:
                for color in (0, 1, 2):
                    targets[color].append((gm, 0, 'multiply'))
        return targets
    if cfa_pattern is not None:
        cfa = np.asarray(cfa_pattern, dtype=np.uint8)
        for gm in gain_maps:
            if gm.row_pitch == 2 and gm.col_pitch == 2:
                color = int(cfa[gm.top % 2, gm.left % 2])
                if 0 <= color < len(_CFA_RGB_TARGETS):
                    for target in _CFA_RGB_TARGETS[color]:
                        targets[target].append((gm, 0, 'average'))
            elif gm.row_pitch == 1 and gm.col_pitch == 1 and gm.map_planes == 1:
                for color in (0, 1, 2):
                    targets[color].append((gm, 0, 'average'))
            elif gm.row_pitch == 1 and gm.col_pitch == 1:
                for color in (0, 1, 2):
                    mp = min(color, gm.map_planes - 1)
                    targets[color].append((gm, mp, 'average'))
        return targets
    for gm in gain_maps:
        for color in range(gm.plane, min(3, gm.plane + gm.planes)):
            mp = 0 if gm.map_planes == 1 else min(color - gm.plane, gm.map_planes - 1)
            targets[color].append((gm, mp, 'multiply'))
    return targets


def apply_gain_maps_bgr_u16(
    image_bgr: np.ndarray,
    gain_maps: tuple[GainMapOpcode, ...],
    *,
    active_area: tuple[int, int, int, int] | None,
    crop_origin: tuple[float, float] = (0.0, 0.0),
    crop_size: tuple[float, float] | None = None,
    cfa_pattern: np.ndarray | None = None,
    orientation: int = 1,
    is_bgr: bool = True,
    monochrome: bool = False,
    should_cancel=None,
) -> np.ndarray:
    """Apply GainMap opcodes in bounded row strips to an oriented uint16 image."""
    if (not isinstance(image_bgr, np.ndarray) or image_bgr.dtype != np.uint16
            or image_bgr.ndim != 3 or image_bgr.shape[2] != 3):
        raise ValueError("Expected a three-channel uint16 image")
    if not gain_maps:
        return image_bgr
    orientation = int(orientation)
    if orientation not in range(1, 9):
        orientation = 1
    out_h, out_w = image_bgr.shape[:2]
    swap = orientation in (5, 6, 7, 8)
    if active_area is not None:
        top, left, bottom, right = (int(v) for v in active_area)
        active_h, active_w = bottom - top, right - left
    elif crop_size is not None:
        active_w, active_h = int(round(crop_size[0])), int(round(crop_size[1]))
    elif swap:
        active_h, active_w = out_w, out_h
    else:
        active_h, active_w = out_h, out_w
    if active_h < 1 or active_w < 1:
        raise ValueError("Invalid active area for DNG GainMap")
    if crop_size is None:
        crop_w, crop_h = float(active_w), float(active_h)
        crop_x0 = crop_y0 = 0.0
    else:
        crop_w, crop_h = float(crop_size[0]), float(crop_size[1])
        crop_x0, crop_y0 = float(crop_origin[0]), float(crop_origin[1])
    if crop_w <= 0 or crop_h <= 0:
        raise ValueError("Invalid crop size for DNG GainMap")

    targets = _targets_by_channel(gain_maps, cfa_pattern, is_bgr, monochrome)
    if not any(targets.values()):
        return image_bgr

    from core import _native
    kernel = _native.misc_kernel('of_dng_apply_gain_strip_u16')
    use_native = kernel is not None and image_bgr.flags.c_contiguous
    packed: dict[int, tuple] = {}
    if use_native:
        for color in (0, 1, 2):
            color_targets = targets[color]
            if not color_targets:
                continue
            offsets = []
            dims = []
            params = []
            flats = []
            offset = 0
            combine = color_targets[0][2]
            for gm, map_plane, _combine in color_targets:
                grid = np.ascontiguousarray(gm.gains[:, :, map_plane], dtype=np.float32)
                offsets.append(offset)
                flats.append(grid.ravel())
                offset += int(grid.size)
                dims.extend((gm.top, gm.bottom, gm.left, gm.right,
                             gm.map_points_v, gm.map_points_h))
                params.extend((gm.map_origin_v, gm.map_spacing_v,
                               gm.map_origin_h, gm.map_spacing_h))
            gains_flat = (np.concatenate(flats).astype(np.float32, copy=False)
                          if flats else np.zeros(0, np.float32))
            packed[color] = (
                combine == 'multiply', gains_flat,
                np.asarray(offsets, dtype=np.int32),
                np.asarray(dims, dtype=np.int32),
                np.asarray(params, dtype=np.float64),
                len(color_targets))

    for y0 in range(0, out_h, _GAIN_STRIP_ROWS):
        if should_cancel is not None and should_cancel():
            raise InterruptedError("RAW development cancelled")
        y1 = min(out_h, y0 + _GAIN_STRIP_ROWS)
        rows = np.arange(y0, y1, dtype=np.float64)
        cols = np.arange(out_w, dtype=np.float64)
        ny = (rows + 0.5) / out_h
        nx = (cols + 0.5) / out_w
        if not swap:
            v = ny if orientation in (1, 2) else 1.0 - ny
            u = nx if orientation in (1, 4) else 1.0 - nx
            ay_rows = _snap_coordinates(crop_y0 + v * crop_h - 0.5)
            ax_cols = _snap_coordinates(crop_x0 + u * crop_w - 0.5)
            swap_coords = False
        else:
            v = nx if orientation in (5, 8) else 1.0 - nx
            u = ny if orientation in (5, 6) else 1.0 - ny
            ay_cols = _snap_coordinates(crop_y0 + v * crop_h - 0.5)
            ax_rows = _snap_coordinates(crop_x0 + u * crop_w - 0.5)
            swap_coords = True
        if use_native:
            row_axis = ax_rows if swap_coords else ay_rows
            col_axis = ay_cols if swap_coords else ax_cols
            strip_h = y1 - y0
            strip_bgr = np.ascontiguousarray(image_bgr[y0:y1])
            for color in (0, 1, 2):
                if color not in packed:
                    continue
                is_multiply, gains_flat, offsets, dims, params, n_maps = packed[color]
                channel_index = (2 - color) if is_bgr else color
                kernel(
                    strip_bgr, strip_h, out_w, channel_index, is_multiply,
                    row_axis, col_axis, swap_coords, gains_flat,
                    offsets, dims, params, n_maps, 0)
            continue
        for color in (0, 1, 2):
            color_targets = targets[color]
            if not color_targets:
                continue
            combine = color_targets[0][2]
            if combine == 'multiply':
                gain = np.ones((y1 - y0, out_w), dtype=np.float32)
                counts = None
            else:
                gain = np.zeros((y1 - y0, out_w), dtype=np.float32)
                counts = np.zeros((y1 - y0, out_w), dtype=np.uint16)
            for gm, map_plane, _combine in color_targets:
                if not swap_coords:
                    tile, mask = _sample_gain_tile(gm, map_plane, ay_rows, ax_cols, False)
                else:
                    tile, mask = _sample_gain_tile(gm, map_plane, ax_rows, ay_cols, True)
                if combine == 'multiply':
                    gain[mask] *= tile[mask]
                else:
                    gain[mask] += tile[mask]
                    counts[mask] += 1
            if counts is not None:
                valid = counts > 0
                averaged = np.ones(gain.shape, dtype=np.float32)
                averaged[valid] = gain[valid] / counts[valid].astype(np.float32)
                gain = averaged
            channel_index = (2 - color) if is_bgr else color
            channel = image_bgr[y0:y1, :, channel_index]
            scaled = np.rint(channel.astype(np.float32) * gain)
            np.clip(scaled, 0.0, 65535.0, out=scaled)
            channel[:] = scaled.astype(np.uint16)
    if should_cancel is not None and should_cancel():
        raise InterruptedError("RAW development cancelled")
    return image_bgr
