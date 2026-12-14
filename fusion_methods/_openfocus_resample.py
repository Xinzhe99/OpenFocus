"""Bounded OpenFocus C gray reduction and final depth expansion."""
from operator import index
import numpy as np

from core.algorithm_adapters import DEPTH_KERNEL_STARTUP_BYTES
from core.frame_storage import create_transient_frame
from core.resource_policy import require_memory
from fusion_methods._openfocus_axes import _axis_plan, half_gray_axes
from fusion_methods._openfocus_execution import cancellation_check, run_bands

try:  # Frozen builds may exclude the optional compiler runtime.
    from llvmlite import ir
    from numba import types
    from numba.extending import intrinsic
except ImportError:
    ir = types = intrinsic = None

if intrinsic is None:
    def njit(*args, **kwargs):
        """Keep kernels plain when no compiler runtime exists; native C++ or NumPy carries them."""
        def decorate(function):
            function.signatures = frozenset()
            return function
        if len(args) == 1 and not kwargs and callable(args[0]):
            return decorate(args[0])
        return decorate
else:
    from fusion_methods._depth_kernel import njit

_SUPPORT, _BAND_ROWS = np.float32(1.9989999532699585), 128
_LUT = np.frombuffer(np.array([
    1.000000000, 0.997640193, 0.990738153, 0.979559839, 0.964371324, 0.945438623, 0.923027754, 0.897404790,
    0.868835747, 0.837586582, 0.803923428, 0.768112183, 0.730419040, 0.691109836, 0.650450766, 0.608707786,
    0.566146910, 0.523034155, 0.479635596, 0.436217219, 0.393045157, 0.350385249, 0.308503628, 0.267666399,
    0.228139445, 0.190188855, 0.154080644, 0.120080866, 0.088455595, 0.059470784, 0.033392422, 0.010486591,
    -0.009118127, -0.026175674, -0.040942304, -0.053535335, -0.064072095, -0.072669916, -0.079446115, -0.084518000,
    -0.088002943, -0.090018235, -0.090681210, -0.090109192, -0.088419497, -0.085729480, -0.082156427, -0.077817686,
    -0.072830573, -0.067312412, -0.061380532, -0.055152260, -0.048744921, -0.042275835, -0.035862334, -0.029621759,
    -0.023671394, -0.018128583, -0.013110672, -0.008734948, -0.005118754, -0.002379417, -0.000634261, -0.000000612,
], dtype=np.float32).tobytes(), dtype=np.float32)

if intrinsic is None:
    def _fma_f32(left, right, accumulator):
        """Exact float32 fused product-sum, rounded once, without the compiler runtime.

        Mirrors the ``llvm.fma`` intrinsic: left*right+accumulator is computed
        exactly and rounded once to float32 with half-to-even ties, including
        subnormals, overflow, and signed zeros.
        """
        la, lb, lc = float(left), float(right), float(accumulator)
        na, da = la.as_integer_ratio()
        nb, db = lb.as_integer_ratio()
        nc, dc = lc.as_integer_ratio()
        numerator = na * nb * dc + nc * da * db  # the exact sum over one power-of-two denominator
        scale = da.bit_length() + db.bit_length() + dc.bit_length() - 3
        if numerator == 0:
            # Round-to-nearest gives +0 for an exact zero, unless both addends are -0.
            if np.copysign(1.0, la * lb) < 0.0 and np.copysign(1.0, lc) < 0.0:
                return np.float32(-0.0)
            return np.float32(0.0)
        negative = numerator < 0
        magnitude = -numerator if negative else numerator
        bits = magnitude.bit_length()
        exponent = bits - 1 - scale
        normal = exponent >= -126
        keep = bits - 24 if normal else scale - 149  # the subnormal grid is 2**-149
        if keep > 0:
            quotient, remainder = divmod(magnitude, 1 << keep)
            half = 1 << (keep - 1)
            if remainder > half or (remainder == half and quotient & 1):
                quotient += 1  # ties round to even
        else:
            quotient = magnitude << -keep
        if normal:
            if quotient == 1 << 24:  # the rounding carried into the next binade
                quotient >>= 1
                exponent += 1
            if exponent > 127:
                return np.float32(-np.inf) if negative else np.float32(np.inf)
            value = np.ldexp(quotient, exponent - 23)
        else:  # underflow to zero keeps the sign
            value = np.ldexp(quotient, -149)
        return np.float32(-value if negative else value)
else:
    @intrinsic
    def _fma_f32(typing_context, left, right, accumulator):
        if left != types.float32 or right != types.float32 or accumulator != types.float32:
            return None

        def codegen(context, builder, sig, arguments):
            scalar = ir.FloatType()
            return builder.call(builder.module.declare_intrinsic('llvm.fma', [scalar], ir.FunctionType(scalar, [scalar] * 3)), arguments)

        return types.float32(types.float32, types.float32, types.float32), codegen

@njit(nogil=True, fastmath=False)
def _lut_weight(argument):
    position = np.float32(np.float32(abs(argument) / _SUPPORT) * np.float32(63.0))
    if position >= np.float32(63.0):
        return _LUT[63]
    lower = int(position)
    fraction = np.float32(position - np.float32(lower))
    return np.float32(np.float32(np.float32(np.float32(1.0) - fraction) * _LUT[lower]) + np.float32(fraction * _LUT[lower + 1]))

@njit(nogil=True, fastmath=False)
def _fill_half_axis(source_length, indices, weights, counts):
    radius = np.float32(_SUPPORT / np.float32(0.5))
    for position in range(indices.shape[0]):
        center = np.float32(np.float32(2 * position) + np.float32(0.5))
        first, last, count, total = int(np.floor(np.float32(center - radius))), int(np.ceil(np.float32(center + radius))), 0, np.float32(0.0)
        for tap in range(first, last + 1):
            argument = np.float32(np.float32(center - np.float32(tap)) * np.float32(0.5))
            if tap < 0 or tap >= source_length or abs(argument) >= _SUPPORT:
                continue
            raw = np.float32(_lut_weight(argument) / np.float32(2.0))
            indices[position, count], weights[position, count], total, count = tap, raw, np.float32(total + raw), count + 1
        counts[position], reciprocal = count, np.float32(np.float32(1.0) / total)
        for tap in range(count):
            weights[position, tap] = np.float32(weights[position, tap] * reciprocal)

@njit(nogil=True, fastmath=False)
def _fill_linear_axis(source_length, indices, weights, counts):
    target_length = indices.shape[0]
    scale = np.float32(np.float32(target_length) / np.float32(source_length))
    offset = np.float32(np.float32(np.float32(0.5) / scale) - np.float32(0.5))
    for position in range(target_length):
        phase = np.float32(np.float32(np.float32(position) / scale) + offset)
        lower = int(np.floor(phase))
        fraction = np.float32(phase - np.float32(lower))
        indices[position, 0], indices[position, 1] = min(source_length - 1, max(0, lower)), min(source_length - 1, max(0, lower + 1))
        weights[position, 0], weights[position, 1], counts[position] = np.float32(np.float32(1.0) - fraction), fraction, 2

@njit(nogil=True, fastmath=False)
def _store_code(out, x, accumulator):
    rounded = np.float32(accumulator + np.float32(0.5))
    out[x] = 0 if rounded <= np.float32(0.0) else (65535 if rounded >= np.float32(65535.0) else int(rounded))

@njit(nogil=True, fastmath=False)
def _repeats(indices, weights, counts, column, reference):
    taps, base = indices.shape[1], indices[reference, 0] + 2 * (column - reference)
    if counts[column] != taps or base < 0:
        return False
    for tap in range(taps):
        if weights[column, tap] != weights[reference, tap] or indices[column, tap] != base + tap:
            return False
    return True

@njit(nogil=True, fastmath=False)
def _repeated_columns(indices, weights, counts):
    width, taps = indices.shape
    if taps < 2 or taps % 2:
        return 0, 0
    first = 0
    while first < width and not _repeats(indices, weights, counts, first, first):
        first += 1
    last = first
    while last < width and _repeats(indices, weights, counts, last, first):
        last += 1
    return first, last

@njit(nogil=True, fastmath=False)
def _resample_columns(row, out, indices, weights, counts, first, last):
    out, indices, weights, counts = out[first:last], indices[first:last], weights[first:last], counts[first:last]
    for x in range(out.shape[0]):
        accumulator = np.float32(0.0)
        for tap in range(counts[x]):
            accumulator = _fma_f32(weights[x, tap], row[indices[x, tap]], accumulator)
        _store_code(out, x, accumulator)

@njit(nogil=True, fastmath=False)
def _resample_rows(source, output, vertical_indices, vertical_weights, vertical_counts,
                   horizontal_indices, horizontal_weights, horizontal_counts, start, stop, scratch, sums):
    for y in range(start, stop):
        row = scratch[y - start]
        for x in range(source.shape[1]):
            row[x] = np.float32(0.0)
        for tap in range(vertical_counts[y]):
            weight, line = vertical_weights[y, tap], source[vertical_indices[y, tap]]
            for x in range(source.shape[1]):
                row[x] = _fma_f32(weight, np.float32(line[x]), row[x])
    width = output.shape[1]
    first, last = _repeated_columns(horizontal_indices, horizontal_weights, horizontal_counts)
    last = min(last, first + sums.shape[0])
    for y in range(start, stop):
        row, out = scratch[y - start], output[y]
        _resample_columns(row, out, horizontal_indices, horizontal_weights, horizontal_counts, 0, first)
        _resample_columns(row, out, horizontal_indices, horizontal_weights, horizontal_counts, last, width)
        if last > first:
            repeated = out[first:last]
            for x in range(last - first):
                sums[x] = np.float32(0.0)
            for tap in range(0, horizontal_indices.shape[1], 2):
                even, odd, line = horizontal_weights[first, tap], horizontal_weights[first, tap + 1], row[horizontal_indices[first, tap]:]
                for x in range(last - first):
                    sums[x] = _fma_f32(odd, line[2 * x + 1], _fma_f32(even, line[2 * x], sums[x]))
            for x in range(last - first):
                _store_code(repeated, x, sums[x])

_DEFAULT_RESAMPLE_ROWS = _resample_rows

def _resample(source, axes, should_cancel):
    from core._native import load_native
    from fusion_methods.openfocus_ab import _check_cancel
    check = cancellation_check(lambda: _check_cancel(should_cancel))
    check()
    vertical, horizontal = axes
    height, width = vertical.indices.shape[0], horizontal.indices.shape[0]
    native = (load_native() if (_resample_rows is _DEFAULT_RESAMPLE_ROWS and source.dtype == np.uint16
                                and source.ndim == 2 and source.strides[1] == 2) else None)
    if native is not None and hasattr(native, 'of_resample_rows_u16'):
        output = create_transient_frame((height, width), np.uint16)
        src_nd = source if type(source) is np.ndarray else source.view(np.ndarray)
        out_nd = output if type(output) is np.ndarray else output.view(np.ndarray)
        run_bands(height, _BAND_ROWS, lambda start, stop: (
            check(), native.of_resample_rows_u16(src_nd, out_nd, vertical.indices, vertical.weights, vertical.counts,
                                                horizontal.indices, horizontal.weights, horizontal.counts, start, stop),
            check()), scratch_bytes=source.shape[1] * 4 + width * 4)
        check()
        return output
    if not _resample_rows.signatures:
        require_memory(DEPTH_KERNEL_STARTUP_BYTES)
    output = create_transient_frame((height, width), np.uint16)
    scratch_shape = (min(_BAND_ROWS, height) + 1, source.shape[1])
    run_bands(height, _BAND_ROWS, lambda start, stop, scratch: (
        check(), _resample_rows(source, output, vertical.indices, vertical.weights, vertical.counts,
                                horizontal.indices, horizontal.weights, horizontal.counts, start, stop, scratch, scratch[-1]),
        check()), scratch_bytes=scratch_shape[0] * scratch_shape[1] * 4,
        workspace=lambda: create_transient_frame(scratch_shape, np.float32))
    check()
    return output

def half_gray(gray, should_cancel=None, *, axes=None):
    gray = np.asarray(gray)
    if gray.ndim != 2 or min(gray.shape) <= 0:
        raise ValueError('Gray reduction requires a nonempty 2D plane')
    if axes is None:
        axes = half_gray_axes(*gray.shape)
    else:
        for axis, length in zip(axes, gray.shape):
            if axis.source_length != length or axis.indices.shape[0] != max(1, length // 2):
                raise ValueError('Gray axis plan does not match the source')
    return _resample(gray, axes, should_cancel)

def expand_depth(depth, shape, should_cancel=None):
    depth = np.asarray(depth)
    if depth.ndim != 2 or min(depth.shape) <= 0:
        raise ValueError('Depth expansion requires a nonempty 2D plane')
    height, width = map(index, shape)
    if height <= 0 or width <= 0:
        raise ValueError('Depth canvas dimensions must be positive')
    return _resample(depth, (_axis_plan(depth.shape[0], height, linear=True), _axis_plan(depth.shape[1], width, linear=True)), should_cancel)
