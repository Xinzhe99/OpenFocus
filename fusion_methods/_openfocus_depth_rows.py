"""Exact depth elementwise rows; callers allocate and bound cancellation work."""
import numpy as np

from fusion_methods._depth_kernel import njit
from fusion_methods._openfocus_kernels import get_nb_merge_rows, merge_rows

_nb_merge_rows = get_nb_merge_rows()


def reciprocal32(divisor):
    """Round 2**32 / divisor up for bounded, exact unsigned division."""
    return ((1 << 32) + divisor - 1) // divisor


_ACTIVITY_RECIPROCALS = np.array([reciprocal32(d) for d in range(10, 111)], dtype=np.int64)


@njit(nogil=True, inline='always')
def _normalized_difference(value, mean):
    maximum = max(value, mean)
    denominator = (maximum * 100 * np.int64(0x80008001)) >> 47
    return min(65535, ((110 * abs(value - mean)) * _ACTIVITY_RECIPROCALS[denominator]) >> 32)


@njit(nogil=True)
def _nb_activity_rows(gray, fine, output, start, stop):
    if start >= stop or gray.size == 0:
        return
    width = gray.shape[1]
    for y in range(start, stop):
        g_row, f_row, o_row = gray[y], fine[y], output[y]
        for x in range(width):
            o_row[x] = _normalized_difference(np.int64(g_row[x]), np.int64(f_row[x]))


@njit(nogil=True)
def _reflect(position, length):
    if length == 1:
        return 0
    period = 2 * (length - 1)
    position %= period
    return period - position if position >= length else position


@njit(nogil=True)
def _nb_detail_rows(gray, output, row_offset):
    if output.size == 0 or gray.size == 0:
        return
    height, width = gray.shape
    out_h, out_w = output.shape
    for y in range(out_h):
        y0 = min(2 * (y + row_offset), height - 1)
        y1 = min(y0 + 1, height - 1)
        r0, r1, out = gray[y0], gray[y1], output[y]
        for x in range(out_w):
            x0 = min(2 * x, width - 1)
            x1 = min(x0 + 1, width - 1)
            a, b, c, d = np.int64(r0[x0]), np.int64(r0[x1]), np.int64(r1[x0]), np.int64(r1[x1])
            mean = (a + b + c + d) >> 2
            out[x] = (_normalized_difference(a, mean) + _normalized_difference(b, mean)
                      + _normalized_difference(c, mean) + _normalized_difference(d, mean)) >> 2


@njit(nogil=True)
def _nb_smooth_detail_rows(detail, output, start, stop, columns=None):
    if start >= stop or detail.size == 0:
        return
    height, width = detail.shape
    if columns is None:
        columns = np.empty(width, np.int32)
    r0, r1, r2 = detail[_reflect(start - 2, height)], detail[_reflect(start - 1, height)], detail[start]
    r3, r4 = detail[_reflect(start + 1, height)], detail[_reflect(start + 2, height)]
    for x in range(width):
        columns[x] = (np.int32(r0[x]) + np.int32(r1[x]) + np.int32(r2[x])
                      + np.int32(r3[x]) + np.int32(r4[x]))
    use_u64 = isinstance(detail.flat[0], (np.uint8, np.uint16))
    recip25 = np.uint64(0x51EB851F)
    for y in range(start, stop):
        out = output[y]
        if width >= 5 and use_u64:
            total = columns[2] + columns[1] + columns[0] + columns[1] + columns[2]
            out[0] = (np.uint64(total) * recip25) >> np.uint64(35)
            total += columns[3] - columns[2]
            out[1] = (np.uint64(total) * recip25) >> np.uint64(35)
            total += columns[4] - columns[1]
            for x in range(2, width - 3):
                out[x] = (np.uint64(total) * recip25) >> np.uint64(35)
                total += columns[x + 3] - columns[x - 2]
            for x in range(width - 3, width):
                out[x] = (np.uint64(total) * recip25) >> np.uint64(35)
                if x + 1 < width:
                    total += columns[_reflect(x + 3, width)] - columns[x - 2]
        else:
            total = 0
            for dx in range(-2, 3):
                total += columns[_reflect(dx, width)]
            for x in range(width):
                out[x] = total // 25
                if x + 1 < width:
                    entering = x + 3 if x + 3 < width else _reflect(x + 3, width)
                    leaving = x - 2 if x >= 2 else _reflect(x - 2, width)
                    total += columns[entering] - columns[leaving]
        if y + 1 < stop:
            re, rl = detail[_reflect(y + 3, height)], detail[_reflect(y - 2, height)]
            for x in range(width):
                columns[x] += np.int32(re[x]) - np.int32(rl[x])


@njit(nogil=True)
def _nb_initialize_detail_rows(second, winner, start, stop):
    width = second.shape[1]
    for y in range(start, stop):
        s_row, w_row = second[y], winner[y]
        for x in range(width):
            s_row[x] = w_row[x] = 0


@njit(nogil=True)
def _nb_select_detail_rows(activity, best, second, winner, code, start, stop):
    width = activity.shape[1]
    for y in range(start, stop):
        a_row, b_row, s_row, w_row = activity[y], best[y], second[y], winner[y]
        for x in range(width):
            value = a_row[x]
            if value > b_row[x]:
                s_row[x], b_row[x], w_row[x] = b_row[x], value, code
            elif value > s_row[x]:
                s_row[x] = value


@njit(nogil=True)
def _nb_detail_confidence_rows(coarse, best, second, start, stop):
    width = coarse.shape[1]
    for y in range(start, stop):
        c_row, b_row, s_row = coarse[y], best[y], second[y]
        for x in range(width):
            top = np.int64(b_row[x])
            gap = top - np.int64(s_row[x])
            s_row[x] = top >= 128 and top > 4 * (np.int64(c_row[x]) + 1) and 2 * gap > top


@njit(nogil=True)
def _nb_apply_detail_rows(depth, mask, winner, start, stop):
    width = depth.shape[1]
    for y in range(start, stop):
        d_row, m_row, w_row = depth[y], mask[y], winner[y]
        for x in range(width):
            if m_row[x]:
                d_row[x] = w_row[x]


@njit(nogil=True)
def _nb_initialize_activity_rows(activity, depth, votes, reciprocal, start, stop):
    width = activity.shape[1]
    if votes is not None:
        r64 = np.int64(reciprocal)
        for y in range(start, stop):
            a_row, d_row, v_row = activity[y], depth[y], votes[y]
            for x in range(width):
                d_row[x] = 0
                v_row[x] = (np.int64(a_row[x]) * r64) >> 32
    else:
        for y in range(start, stop):
            d_row = depth[y]
            for x in range(width):
                d_row[x] = 0


@njit(nogil=True)
def _nb_select_activity_rows(activity, best, depth, votes, code, reciprocal, start, stop):
    width = activity.shape[1]
    if votes is not None:
        r64 = np.int64(reciprocal)
        for y in range(start, stop):
            a_row, b_row, d_row, v_row = activity[y], best[y], depth[y], votes[y]
            for x in range(width):
                value = a_row[x]
                v_row[x] += (np.int64(value) * r64) >> 32
                if value > b_row[x]:
                    b_row[x], d_row[x] = value, code
    else:
        for y in range(start, stop):
            a_row, b_row, d_row = activity[y], best[y], depth[y]
            for x in range(width):
                value = a_row[x]
                if value > b_row[x]:
                    b_row[x], d_row[x] = value, code


@njit(nogil=True)
def _nb_confidence_hist_rows(best, votes, histogram, start, stop):
    width = best.shape[1]
    for y in range(start, stop):
        b_row, v_row = best[y], votes[y]
        for x in range(width):
            confidence = abs(np.int64(b_row[x]) - np.int64(v_row[x]))
            b_row[x] = confidence
            histogram[confidence] += 1


@njit(nogil=True)
def _nb_guide_rows(best, lut, start, stop):
    ratio, one, width = np.float32(4095.0 / 65535.0), np.float32(1), best.shape[1]
    for y in range(start, stop):
        b_row = best[y]
        for x in range(width):
            position = np.float32(np.float32(b_row[x]) * ratio)
            index = min(4094, max(0, np.int32(position)))
            fraction = np.float32(position - np.float32(index))
            value = np.float32(np.float32(lut[index] * np.float32(one - fraction))
                               + np.float32(lut[index + 1] * fraction))
            b_row[x] = min(65535, max(0, np.int64(value)))


@njit(nogil=True)
def _nb_snap_rows(depth, lut, step, start, stop):
    if start >= stop or depth.size == 0:
        return
    half, width = step >> 1, depth.shape[1]
    if 2 <= step <= 65535 and half >= 1 and isinstance(depth.flat[0], np.uint16):
        step_recip = np.uint64(((1 << 48) + step - 1) // step)
        half_recip = np.uint64(((1 << 48) + half - 1) // half)
        step64, half64 = np.int64(step), np.int64(half)
        for y in range(start, stop):
            d_row = depth[y]
            for x in range(width):
                block = np.int64(d_row[x])
                snapped = np.int64((np.uint64(half64 + block) * step_recip) >> np.uint64(48)) * step64
                distance = block - snapped
                adist = distance if distance >= 0 else -distance
                idx = min(1024, np.int64((np.uint64(adist << 10) * half_recip) >> np.uint64(48)))
                corr = (half64 * lut[idx]) >> 10
                d_row[x] = (snapped + (corr if distance >= 0 else -corr)) & 65535
        return
    for y in range(start, stop):
        d_row = depth[y]
        for x in range(width):
            block = np.int64(d_row[x])
            total = half + block
            snapped = total - total % step
            distance = block - snapped
            signed = ((abs(distance) << 10) // half) * (-1 if distance < 0 else 1)
            correction = half * lut[min(1024, abs(signed))] * (1 if signed > 0 else -1)
            correction = (correction >> 10) if correction >= 0 else -((-correction) >> 10)
            d_row[x] = (snapped + correction) & 65535


@njit(nogil=True)
def _nb_merge_active_rows(accumulator, image, depth, index, step, scale, active, tile_width):
    col = 0
    while col < active.size:
        if not active[col]:
            col += 1
            continue
        left = col * tile_width
        while col < active.size and active[col]:
            col += 1
        right = min(col * tile_width, depth.shape[1])
        _nb_merge_rows(accumulator[:, left:right], image[:, left:right], depth[:, left:right],
                       index, step, 0, depth.shape[0], scale, False, False)


def merge_active_rows(accumulator, image, depth, index, step, scale, active, tile_width):
    """Merge each contiguous run of active tiles in a row band."""
    from core._native import load_native
    native = load_native()
    if native is not None and hasattr(native, 'of_merge_rows'):
        col, active_arr = 0, np.asarray(active)
        total_active, width, height = active_arr.size, depth.shape[1], depth.shape[0]
        while col < total_active:
            if not active_arr[col]:
                col += 1
                continue
            left = col * tile_width
            while col < total_active and active_arr[col]:
                col += 1
            right = min(col * tile_width, width)
            merge_rows(accumulator[:, left:right], image[:, left:right], depth[:, left:right],
                       index, step, 0, height, scale, False, False)
        return
    _nb_merge_active_rows(accumulator, image, depth, index, step, scale, active, tile_width)


def _as_ndarray(arr):
    return None if arr is None else (arr if type(arr) is np.ndarray else arr.view(np.ndarray))


def _u16_rows_2d(*arrays):
    return all(arr.dtype == np.uint16 and arr.ndim == 2 and arr.strides[1] == 2 for arr in arrays)


def _native_fn(attr, *u16_arrays):
    from core._native import load_native
    native = load_native()
    return None if (native is None or not _u16_rows_2d(*u16_arrays)) else getattr(native, attr, None)


def _dispatch_u16(attr, u16_arrays, arrays_for_native, scalars, nb_fn, nb_args):
    if (fn := _native_fn(attr, *u16_arrays)) is not None:
        fn(*(_as_ndarray(a) for a in arrays_for_native), *scalars)
        return
    nb_fn(*nb_args)


def activity_rows(gray, fine, output, start, stop):
    _dispatch_u16('of_activity_rows', (gray, fine, output), (gray, fine, output),
                  (int(start), int(stop)), _nb_activity_rows, (gray, fine, output, start, stop))


def detail_rows(gray, output, row_offset):
    _dispatch_u16('of_detail_rows', (gray, output), (gray, output), (int(row_offset),),
                  _nb_detail_rows, (gray, output, row_offset))


def smooth_detail_rows(detail, output, start, stop, columns=None):
    from core._native import load_native
    native = load_native()
    if (native is not None and hasattr(native, 'of_smooth_detail_rows')
            and detail.dtype in (np.uint16, np.int32) and output.dtype in (np.uint16, np.int32)
            and detail.ndim == 2 and output.ndim == 2
            and detail.strides[1] == detail.itemsize and output.strides[1] == output.itemsize):
        native.of_smooth_detail_rows(_as_ndarray(detail), _as_ndarray(output), int(start), int(stop))
        return
    _nb_smooth_detail_rows(detail, output, start, stop, columns)


def initialize_detail_rows(second, winner, start, stop):
    _dispatch_u16('of_initialize_detail_rows', (second, winner), (second, winner),
                  (int(start), int(stop)), _nb_initialize_detail_rows, (second, winner, start, stop))


def select_detail_rows(activity, best, second, winner, code, start, stop):
    _dispatch_u16('of_select_detail_rows', (activity, best, second, winner),
                  (activity, best, second, winner), (int(code), int(start), int(stop)),
                  _nb_select_detail_rows, (activity, best, second, winner, code, start, stop))


def detail_confidence_rows(coarse, best, second, start, stop):
    _dispatch_u16('of_detail_confidence_rows', (coarse, best, second), (coarse, best, second),
                  (int(start), int(stop)), _nb_detail_confidence_rows, (coarse, best, second, start, stop))


def apply_detail_rows(depth, mask, winner, start, stop):
    _dispatch_u16('of_apply_detail_rows', (depth, mask, winner), (depth, mask, winner),
                  (int(start), int(stop)), _nb_apply_detail_rows, (depth, mask, winner, start, stop))


def initialize_activity_rows(activity, depth, votes, reciprocal, start, stop):
    check = (activity, depth) if votes is None else (activity, depth, votes)
    _dispatch_u16('of_initialize_activity_rows', check, (activity, depth, votes),
                  (int(reciprocal), int(start), int(stop)),
                  _nb_initialize_activity_rows, (activity, depth, votes, reciprocal, start, stop))


def select_activity_rows(activity, best, depth, votes, code, reciprocal, start, stop):
    check = (activity, best, depth) if votes is None else (activity, best, depth, votes)
    _dispatch_u16('of_select_activity_rows', check, (activity, best, depth, votes),
                  (int(code), int(reciprocal), int(start), int(stop)),
                  _nb_select_activity_rows, (activity, best, depth, votes, code, reciprocal, start, stop))


def confidence_hist_rows(best, votes, histogram, start, stop):
    if ((fn := _native_fn('of_confidence_hist_rows', best, votes)) is not None
            and histogram.dtype == np.int64 and histogram.ndim == 1 and histogram.strides[0] == 8):
        fn(_as_ndarray(best), _as_ndarray(votes), _as_ndarray(histogram), int(start), int(stop))
        return
    _nb_confidence_hist_rows(best, votes, histogram, start, stop)


def guide_rows(best, lut, start, stop):
    if (fn := _native_fn('of_guide_rows', best)) is not None:
        lut_f32 = lut if (lut.dtype == np.float32 and lut.strides[0] == 4) else np.ascontiguousarray(lut, dtype=np.float32)
        fn(_as_ndarray(best), _as_ndarray(lut_f32), int(start), int(stop))
        return
    _nb_guide_rows(best, lut, start, stop)


def snap_rows(depth, lut, step, start, stop):
    if (fn := _native_fn('of_snap_rows', depth)) is not None:
        lut_i32 = lut if (lut.dtype == np.int32 and lut.strides[0] == 4) else np.ascontiguousarray(lut, dtype=np.int32)
        fn(_as_ndarray(depth), _as_ndarray(lut_i32), int(step), int(start), int(stop))
        return
    _nb_snap_rows(depth, lut, step, start, stop)


_DEFAULT_MERGE_ACTIVE_ROWS = merge_active_rows
_DEFAULT_ACTIVITY_ROWS = activity_rows
_DEFAULT_DETAIL_ROWS = detail_rows
_DEFAULT_SMOOTH_DETAIL_ROWS = smooth_detail_rows
_DEFAULT_INITIALIZE_DETAIL_ROWS = initialize_detail_rows
_DEFAULT_SELECT_DETAIL_ROWS = select_detail_rows
_DEFAULT_DETAIL_CONFIDENCE_ROWS = detail_confidence_rows
_DEFAULT_APPLY_DETAIL_ROWS = apply_detail_rows
_DEFAULT_INITIALIZE_ACTIVITY_ROWS = initialize_activity_rows
_DEFAULT_SELECT_ACTIVITY_ROWS = select_activity_rows
_DEFAULT_CONFIDENCE_HIST_ROWS = confidence_hist_rows
_DEFAULT_GUIDE_ROWS = guide_rows
_DEFAULT_SNAP_ROWS = snap_rows
