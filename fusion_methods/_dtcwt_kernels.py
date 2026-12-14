"""Stack-size-independent 3x3 majority voting and native DTCWT helpers."""
from functools import lru_cache

import numpy as np


def _magnitude_scratch(size, dtype):
    # NumPy 1.26 treats touching buffers as overlapping and can use a scalar
    # complex absolute value with different rounding. Leave a gap on both sides.
    return np.empty(size + 2, dtype=dtype)[1:-1]


def _vote(labels, output, start, stop):
    height, width = labels.shape
    for y in range(start, stop):
        above, below = max(0, y - 1), min(height - 1, y + 1)
        for x in range(width):
            left, right = max(0, x - 1), min(width - 1, x + 1)
            neighbors = (
                labels[above, left], labels[above, x], labels[above, right],
                labels[y, left], labels[y, x], labels[y, right],
                labels[below, left], labels[below, x], labels[below, right],
            )
            best_label = neighbors[0]
            if (neighbors[1] == neighbors[2] == neighbors[3] == neighbors[4]
                    == neighbors[5] == neighbors[6] == neighbors[7] == neighbors[8] == best_label):
                output[y, x] = best_label
                continue
            best_count = 0
            for first in range(9):
                label, count = neighbors[first], 1
                for later in range(first + 1, 9):
                    if neighbors[later] == label:
                        count += 1
                if count > best_count or (count == best_count and label < best_label):
                    best_count, best_label = count, label
            output[y, x] = best_label


def _native_vote():
    """Return the C++17 3x3 vote kernel when the native extension provides it."""
    from core._native import load_native
    mod = load_native()
    return getattr(mod, "of_dtcwt_vote_rows", None) if mod is not None else None


@lru_cache(maxsize=1)
def _compiled_vote():
    from fusion_methods._depth_kernel import njit
    return njit(nogil=True)(_vote)


def consistent_vote():
    """Return the exact vote: C++17 native first, Numba when available, NumPy last."""
    from core.resource_policy import ResourceLimitError
    if (native := _native_vote()) is not None:
        return native
    try:
        return _compiled_vote()
    except (ImportError, ResourceLimitError):
        return _vote


def plan_dtcwt_shapes(height: int, width: int, nlevels: int):
    """Return ``((r0, c0), hp_shapes, lp_shape)`` matching ``Transform2d.forward``."""
    height, width, nlevels = max(1, int(height)), max(1, int(width)), int(nlevels)
    r, c = height + (height & 1), width + (width & 1)
    r0, c0 = r, c
    if nlevels <= 0:
        return (r0, c0), (), (r0, c0)
    hp_shapes = [(r >> 1, c >> 1)]
    for _ in range(1, nlevels):
        r = (r + (2 if r % 4 else 0)) >> 1
        c = (c + (2 if c % 4 else 0)) >> 1
        hp_shapes.append((r >> 1, c >> 1))
    return (r0, c0), tuple(hp_shapes), (r, c)


def _reflect_idx_scalar(idx: int, length: int) -> int:
    if length <= 1:
        return 0
    while idx < 0 or idx >= length:
        if idx < 0:
            idx = -idx - 1
        if idx >= length:
            idx = 2 * length - 1 - idx
    return idx


def make_reflect_table(length: int, pad: int, pad4: bool = False) -> np.ndarray:
    """Build an index lookup table replicating dtcwt's symmetric extension."""
    extra = 1 if (pad4 and (length % 4 != 0)) else 0
    ext_len = length + 2 * extra
    total = ext_len + 2 * pad
    out = np.empty(total, dtype=np.int32)
    for k in range(total):
        j = _reflect_idx_scalar(k - pad, ext_len)
        out[k] = min(max(j - 1, 0), length - 1) if extra else j
    return out


def get_native_dtcwt():
    """Return disk-cached native DTCWT engine, or ``None`` if unavailable."""
    from core.resource_policy import ResourceLimitError
    try:
        from fusion_methods import _dtcwt_native
        return _dtcwt_native.get_engine()
    except (ImportError, ResourceLimitError):
        return None
