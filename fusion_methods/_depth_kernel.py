"""CPU Q12 recurrence reference fallback (native C++17 runs in production)."""
import numpy as np

NUMBA_AVAILABLE = False


def njit(*args, **kwargs):
    """Identity decorator retaining plain reference kernels without Numba."""
    def decorate(function):
        if not hasattr(function, "signatures"):
            function.signatures = ()
        if not hasattr(function, "compile"):
            function.compile = lambda *_a, **_kw: function
        return function
    if len(args) == 1 and not kwargs and callable(args[0]):
        return decorate(args[0])
    return decorate


@njit(nogil=True)
def axis_block(src, guide, first, output, acc, q, t, tm, tl, start, stop, left, right, backward):
    """Advance one column strip, wrapping state in uint32 across row slices."""
    height, cols = src.shape[0], right - left
    c2048, u1, u3, u4, u12 = np.uint32(2048), np.uint32(1), np.uint32(3), np.uint32(4), np.uint32(12)

    if guide is None:
        q32, t16 = np.uint32(q), np.uint32(t) * np.uint32(16)
        if not backward:
            for y in range(start, stop):
                s_row, f_row = src[y, left:right], first[y]
                for col in range(cols):
                    inn = np.uint32(np.uint32(s_row[col]) * t16)
                    st = np.uint32(acc[col] + c2048 + inn) >> u12
                    f_row[col] = np.uint16((st + u4) >> u4)
                    acc[col] = np.uint32(st * q32 + inn)
        else:
            for y in range(stop - 1, start - 1, -1):
                s_row, f_row, o_row = src[y, left:right], first[y], output[y, left:right]
                for col in range(cols):
                    inn = np.uint32(np.uint32(s_row[col]) * t16)
                    st = np.uint32(acc[col] + c2048 + inn) >> u12
                    o_row[col] = np.uint16((((st + u3) >> u4) + u1 + np.uint32(f_row[col])) >> u1)
                    acc[col] = np.uint32(st * q32 + inn)
        return

    tm32, tl32 = np.uint32(tm), np.uint32(tl)
    c4096, c65536, u2, u16 = np.uint32(4096), np.uint32(65536), np.uint32(2), np.uint32(16)
    if not backward:
        for y in range(start, stop):
            s_row, g_row, f_row = src[y, left:right], guide[y, left:right], first[y]
            p_row = s_row if y == 0 else src[y - 1, left:right]
            for col in range(cols):
                v, p, s = np.uint32(s_row[col]), np.uint32(p_row[col]), np.uint32(g_row[col])
                amt = np.uint32((c65536 - s) * tl32 + s * tm32) >> u16
                st = np.uint32((c4096 - u2 * amt) * acc[col] + c2048 + (v + p) * (amt << u4)) >> u12
                acc[col] = st
                f_row[col] = (st + u4) >> u4
    else:
        for y in range(stop - 1, start - 1, -1):
            s_row, g_row, f_row, o_row = (
                src[y, left:right], guide[y, left:right], first[y], output[y, left:right]
            )
            at_end = (y == height - 1)
            p_row = s_row if at_end else src[y + 1, left:right]
            for col in range(cols):
                v, s = np.uint32(s_row[col]), np.uint32(g_row[col])
                p = f_row[col] if at_end else np.uint32(p_row[col])
                amt = np.uint32((c65536 - s) * tl32 + s * tm32) >> u16
                st = np.uint32((c4096 - u2 * amt) * acc[col] + c2048 + (v + p) * (amt << u4)) >> u12
                acc[col] = st
                o_row[col] = np.uint16((((st + u3) >> u4) + u1 + np.uint32(f_row[col])) >> u1)


@njit(nogil=True)
def _pack_rows_T(orig, dst, left, right):
    rows, width = right - left, orig.shape[1]
    for x0 in range(0, width, 16):
        x1 = min(width, x0 + 16)
        for col in range(rows):
            y = left + col
            for x in range(x0, x1):
                dst[x, col] = orig[y, x]


@njit(nogil=True)
def _unpack_rows_T(src_buf, orig_out, left, right):
    rows, width = right - left, orig_out.shape[1]
    for y0 in range(0, rows, 16):
        y1 = min(rows, y0 + 16)
        for x0 in range(0, width, 16):
            x1 = min(width, x0 + 16)
            for col in range(y0, y1):
                y = left + col
                for x in range(x0, x1):
                    orig_out[y, x] = src_buf[x, col]


_DEFAULT_AXIS_BLOCK = axis_block
_DEFAULT_PACK_ROWS = _pack_rows_T
_DEFAULT_UNPACK_ROWS = _unpack_rows_T


def prepare_depth_kernel(guided=True, should_cancel=None):
    """No-op hook retained for callers; depth kernels are precompiled in C++17."""
    from fusion_methods.openfocus_ab import _check_cancel
    _check_cancel(should_cancel)
