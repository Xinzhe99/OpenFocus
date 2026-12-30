#include "module_bindings.hpp"
#include "raw_kernels.hpp"

#include <nanobind/stl/string.h>
#include <nanobind/stl/vector.h>

#include <cstdint>
#include <cstring>
#include <functional>
#include <stdexcept>
#include <string>
#include <vector>

#include "async_pipeline.hpp"
#include "openfocus_a_weber.hpp"
#include "openfocus_c.hpp"
#include "openfocus_pipeline.hpp"

namespace nb = nanobind;

namespace {

using openfocus::AnyCpuArray;
using openfocus::ConstAnyCpuArray;
using openfocus::U16_2D;
using openfocus::naturally_aligned;

nb::dict ring_summary_dict(size_t consumed, size_t allocated_bytes,
                           bool order_ok, bool checksum_ok, bool cancelled) {
    nb::dict result;
    result["consumed"] = consumed;
    result["allocated_bytes"] = allocated_bytes;
    result["order_ok"] = order_ok;
    result["checksum_ok"] = checksum_ok;
    result["cancelled"] = cancelled;
    return result;
}

nb::dict of_ring_self_test_cpp_py(size_t num_frames, size_t num_slots,
                                  int num_workers, size_t slot_bytes,
                                  int64_t cancel_at, int64_t fail_at) {
    openfocus::RingSelfTestResult result;
    {
        nb::gil_scoped_release release;
        result = openfocus::of_ring_self_test_cpp(
            num_frames, num_slots, num_workers, slot_bytes, cancel_at, fail_at);
    }
    return ring_summary_dict(result.consumed, result.allocated_bytes,
                             result.order_ok, result.checksum_ok, result.cancelled);
}

nb::dict of_ring_warp_gain_stack_cpp_py(
    ConstAnyCpuArray frames, ConstAnyCpuArray matrices, ConstAnyCpuArray gains,
    ConstAnyCpuArray wtab, AnyCpuArray output,
    int64_t out_h, int64_t out_w, int num_slots, int num_workers,
    bool allow_simd, int64_t cancel_at
) {
    const bool u8 = frames.dtype() == nb::dtype<uint8_t>();
    if ((!u8 && frames.dtype() != nb::dtype<uint16_t>())) {
        throw std::invalid_argument("ring warp: uint8 or uint16 RGB frames required");
    }
    if (frames.ndim() != 4 || frames.shape(0) < 1 || frames.shape(1) < 1
            || frames.shape(2) < 1 || frames.shape(3) != 3) {
        throw std::invalid_argument("ring warp: frames must be (N, H, W, 3)");
    }
    const size_t num_frames = frames.shape(0);
    const int64_t height = static_cast<int64_t>(frames.shape(1));
    const int64_t width = static_cast<int64_t>(frames.shape(2));
    if (frames.stride(3) != 1 || frames.stride(2) != 3
            || frames.stride(1) != width * 3 || frames.stride(0) != height * width * 3) {
        throw std::invalid_argument("ring warp: frames must be contiguous RGB");
    }
    if (out_h <= 0 || out_w <= 0) {
        throw std::invalid_argument("ring warp: output dimensions must be positive");
    }
    if (output.dtype() != frames.dtype() || output.ndim() != 4
            || output.shape(0) != num_frames
            || output.shape(1) != static_cast<size_t>(out_h)
            || output.shape(2) != static_cast<size_t>(out_w)
            || output.shape(3) != 3) {
        throw std::invalid_argument("ring warp: output must match (N, out_h, out_w, 3) and frame dtype");
    }
    if (output.stride(3) != 1 || output.stride(2) != 3
            || output.stride(1) != out_w * 3 || output.stride(0) != out_h * out_w * 3) {
        throw std::invalid_argument("ring warp: output must be contiguous RGB");
    }
    if (!u8 && (!naturally_aligned<uint16_t>(frames.data())
                || !naturally_aligned<uint16_t>(output.data()))) {
        throw std::invalid_argument("ring warp: uint16 arrays must be naturally aligned");
    }

    const bool mat_f64 = matrices.dtype() == nb::dtype<double>();
    const bool mat_f32 = matrices.dtype() == nb::dtype<float>();
    if (!mat_f64 && !mat_f32) {
        throw std::invalid_argument("ring warp: matrices must be float64 or float32");
    }
    int64_t mat_frame_stride = 0;
    bool mat_affine = false;
    if (matrices.ndim() == 2) {
        const int64_t cols = static_cast<int64_t>(matrices.shape(1));
        if (matrices.shape(0) != num_frames || (cols != 6 && cols != 9)
                || matrices.stride(1) != 1 || matrices.stride(0) < cols) {
            throw std::invalid_argument("ring warp: matrices must be row-packed (N, 9), (N, 6), (N, 3, 3) or (N, 2, 3)");
        }
        mat_frame_stride = matrices.stride(0);
        mat_affine = cols == 6;
    } else if (matrices.ndim() == 3) {
        const int64_t rows = static_cast<int64_t>(matrices.shape(1));
        const int64_t cols = static_cast<int64_t>(matrices.shape(2));
        if (matrices.shape(0) != num_frames || cols != 3
                || (rows != 2 && rows != 3)
                || matrices.stride(2) != 1 || matrices.stride(1) != 3
                || matrices.stride(0) < rows * 3) {
            throw std::invalid_argument("ring warp: matrices must be row-packed (N, 9), (N, 6), (N, 3, 3) or (N, 2, 3)");
        }
        mat_frame_stride = matrices.stride(0);
        mat_affine = rows == 2;
    } else {
        throw std::invalid_argument("ring warp: matrices must be (N, 9), (N, 6), (N, 3, 3) or (N, 2, 3)");
    }
    if ((mat_f64 && !naturally_aligned<double>(matrices.data()))
            || (mat_f32 && !naturally_aligned<float>(matrices.data()))) {
        throw std::invalid_argument("ring warp: matrices must be naturally aligned");
    }
    std::vector<double> minv(num_frames * 9u);
    for (size_t frame = 0; frame < num_frames; ++frame) {
        const size_t base = frame * static_cast<size_t>(mat_frame_stride);
        const size_t dest = frame * 9u;
        const int64_t src_vals = mat_affine ? 6 : 9;
        for (int64_t i = 0; i < src_vals; ++i) {
            double value;
            if (mat_f64) {
                value = static_cast<const double*>(matrices.data())[base + static_cast<size_t>(i)];
            } else {
                value = static_cast<double>(static_cast<const float*>(matrices.data())[base + static_cast<size_t>(i)]);
            }
            if (!std::isfinite(value)) {
                throw std::invalid_argument("ring warp: matrices must be finite");
            }
            minv[dest + static_cast<size_t>(i)] = value;
        }
        if (mat_affine) {
            minv[dest + 6] = 0.0;
            minv[dest + 7] = 0.0;
            minv[dest + 8] = 1.0;
        }
    }

    const bool gain_f64 = gains.dtype() == nb::dtype<double>();
    const bool gain_f32 = gains.dtype() == nb::dtype<float>();
    if (!gain_f64 && !gain_f32) {
        throw std::invalid_argument("ring warp: gains must be float32 or float64");
    }
    int64_t gain_cols = 0;
    if (gains.ndim() == 1 && gains.shape(0) == num_frames && gains.stride(0) == 1) {
        gain_cols = 1;
    } else if (gains.ndim() == 2 && gains.shape(0) == num_frames
            && (gains.shape(1) == 1 || gains.shape(1) == 3)
            && gains.stride(1) == 1 && gains.stride(0) == static_cast<int64_t>(gains.shape(1))) {
        gain_cols = static_cast<int64_t>(gains.shape(1));
    } else {
        throw std::invalid_argument("ring warp: gains must be contiguous (N,), (N, 1) or (N, 3)");
    }
    if ((gain_f64 && !naturally_aligned<double>(gains.data()))
            || (gain_f32 && !naturally_aligned<float>(gains.data()))) {
        throw std::invalid_argument("ring warp: gains must be naturally aligned");
    }
    std::vector<float> gains3(num_frames * 3u);
    for (size_t frame = 0; frame < num_frames; ++frame) {
        for (int64_t c = 0; c < 3; ++c) {
            const size_t index = frame * static_cast<size_t>(gain_cols)
                + static_cast<size_t>(gain_cols == 1 ? 0 : c);
            double value;
            if (gain_f64) {
                value = static_cast<const double*>(gains.data())[index];
            } else {
                value = static_cast<double>(static_cast<const float*>(gains.data())[index]);
            }
            if (!std::isfinite(value)) {
                throw std::invalid_argument("ring warp: gains must be finite");
            }
            gains3[frame * 3u + static_cast<size_t>(c)] = static_cast<float>(value);
        }
    }

    if (wtab.dtype() != (u8 ? nb::dtype<int16_t>() : nb::dtype<float>()) || wtab.ndim() != 2
            || wtab.shape(0) != 1024 || wtab.shape(1) != 64
            || wtab.stride(1) != 1 || wtab.stride(0) != 64) {
        throw std::invalid_argument("ring warp: a matching contiguous 1024x64 weight table is required");
    }
    if (!(u8 ? naturally_aligned<int16_t>(wtab.data()) : naturally_aligned<float>(wtab.data()))) {
        throw std::invalid_argument("ring warp: weight table must be naturally aligned");
    }

    const int itemsize = u8 ? 1 : 2;
    openfocus::RingWarpGainSummary summary;
    {
        nb::gil_scoped_release release;
        summary = openfocus::of_ring_warp_gain_reduce_cpp(
            static_cast<const uint8_t*>(frames.data()), itemsize, num_frames,
            height, width, minv.data(), gains3.data(), wtab.data(),
            static_cast<uint8_t*>(output.data()), out_h, out_w,
            static_cast<size_t>(num_slots), num_workers, allow_simd, cancel_at);
    }
    return ring_summary_dict(summary.consumed, summary.allocated_bytes,
                             summary.order_ok, summary.checksum_ok, summary.cancelled);
}

std::vector<double> ring_build_inverse_matrices(
    const ConstAnyCpuArray& matrices, size_t num_frames, const char* label
) {
    const std::string prefix = std::string(label) + ": ";
    const bool mat_f64 = matrices.dtype() == nb::dtype<double>();
    const bool mat_f32 = matrices.dtype() == nb::dtype<float>();
    if (!mat_f64 && !mat_f32) {
        throw std::invalid_argument(prefix + "matrices must be float64 or float32");
    }
    int64_t mat_frame_stride = 0;
    bool mat_affine = false;
    if (matrices.ndim() == 2) {
        const int64_t cols = static_cast<int64_t>(matrices.shape(1));
        if (matrices.shape(0) != num_frames || (cols != 6 && cols != 9)
                || matrices.stride(1) != 1 || matrices.stride(0) < cols) {
            throw std::invalid_argument(prefix + "matrices must be row-packed (N, 9), (N, 6), (N, 3, 3) or (N, 2, 3)");
        }
        mat_frame_stride = matrices.stride(0);
        mat_affine = cols == 6;
    } else if (matrices.ndim() == 3) {
        const int64_t rows = static_cast<int64_t>(matrices.shape(1));
        const int64_t cols = static_cast<int64_t>(matrices.shape(2));
        if (matrices.shape(0) != num_frames || cols != 3
                || (rows != 2 && rows != 3)
                || matrices.stride(2) != 1 || matrices.stride(1) != 3
                || matrices.stride(0) < rows * 3) {
            throw std::invalid_argument(prefix + "matrices must be row-packed (N, 9), (N, 6), (N, 3, 3) or (N, 2, 3)");
        }
        mat_frame_stride = matrices.stride(0);
        mat_affine = rows == 2;
    } else {
        throw std::invalid_argument(prefix + "matrices must be (N, 9), (N, 6), (N, 3, 3) or (N, 2, 3)");
    }
    if ((mat_f64 && !naturally_aligned<double>(matrices.data()))
            || (mat_f32 && !naturally_aligned<float>(matrices.data()))) {
        throw std::invalid_argument(prefix + "matrices must be naturally aligned");
    }
    std::vector<double> minv(num_frames * 9u);
    for (size_t frame = 0; frame < num_frames; ++frame) {
        const size_t base = frame * static_cast<size_t>(mat_frame_stride);
        const size_t dest = frame * 9u;
        const int64_t src_vals = mat_affine ? 6 : 9;
        for (int64_t i = 0; i < src_vals; ++i) {
            double value;
            if (mat_f64) {
                value = static_cast<const double*>(matrices.data())[base + static_cast<size_t>(i)];
            } else {
                value = static_cast<double>(static_cast<const float*>(matrices.data())[base + static_cast<size_t>(i)]);
            }
            if (!std::isfinite(value)) {
                throw std::invalid_argument(prefix + "matrices must be finite");
            }
            minv[dest + static_cast<size_t>(i)] = value;
        }
        if (mat_affine) {
            minv[dest + 6] = 0.0;
            minv[dest + 7] = 0.0;
            minv[dest + 8] = 1.0;
        }
    }
    return minv;
}

std::vector<float> ring_build_gains_rgb(
    const ConstAnyCpuArray& gains, size_t num_frames, const char* label
) {
    const std::string prefix = std::string(label) + ": ";
    const bool gain_f64 = gains.dtype() == nb::dtype<double>();
    const bool gain_f32 = gains.dtype() == nb::dtype<float>();
    if (!gain_f64 && !gain_f32) {
        throw std::invalid_argument(prefix + "gains must be float32 or float64");
    }
    int64_t gain_cols = 0;
    if (gains.ndim() == 1 && gains.shape(0) == num_frames && gains.stride(0) == 1) {
        gain_cols = 1;
    } else if (gains.ndim() == 2 && gains.shape(0) == num_frames
            && (gains.shape(1) == 1 || gains.shape(1) == 3)
            && gains.stride(1) == 1 && gains.stride(0) == static_cast<int64_t>(gains.shape(1))) {
        gain_cols = static_cast<int64_t>(gains.shape(1));
    } else {
        throw std::invalid_argument(prefix + "gains must be contiguous (N,), (N, 1) or (N, 3)");
    }
    if ((gain_f64 && !naturally_aligned<double>(gains.data()))
            || (gain_f32 && !naturally_aligned<float>(gains.data()))) {
        throw std::invalid_argument(prefix + "gains must be naturally aligned");
    }
    std::vector<float> gains3(num_frames * 3u);
    for (size_t frame = 0; frame < num_frames; ++frame) {
        for (int64_t c = 0; c < 3; ++c) {
            const size_t index = frame * static_cast<size_t>(gain_cols)
                + static_cast<size_t>(gain_cols == 1 ? 0 : c);
            double value;
            if (gain_f64) {
                value = static_cast<const double*>(gains.data())[index];
            } else {
                value = static_cast<double>(static_cast<const float*>(gains.data())[index]);
            }
            if (!std::isfinite(value)) {
                throw std::invalid_argument(prefix + "gains must be finite");
            }
            gains3[frame * 3u + static_cast<size_t>(c)] = static_cast<float>(value);
        }
    }
    return gains3;
}

void ring_validate_weight_table(
    const ConstAnyCpuArray& wtab, bool u8, const char* label
) {
    const std::string prefix = std::string(label) + ": ";
    if (wtab.dtype() != (u8 ? nb::dtype<int16_t>() : nb::dtype<float>()) || wtab.ndim() != 2
            || wtab.shape(0) != 1024 || wtab.shape(1) != 64
            || wtab.stride(1) != 1 || wtab.stride(0) != 64) {
        throw std::invalid_argument(prefix + "a matching contiguous 1024x64 weight table is required");
    }
    if (!(u8 ? naturally_aligned<int16_t>(wtab.data()) : naturally_aligned<float>(wtab.data()))) {
        throw std::invalid_argument(prefix + "weight table must be naturally aligned");
    }
}

nb::object ring_as_sequence_fast(const nb::object& obj, const char* what) {
    PyObject* raw = PySequence_Fast(obj.ptr(), what);
    if (raw == nullptr) {
        throw nb::python_error();
    }
    return nb::steal(raw);
}

Py_ssize_t ring_seq_size(const nb::object& seq) {
    return PySequence_Fast_GET_SIZE(seq.ptr());
}

nb::object ring_seq_item(const nb::object& seq, Py_ssize_t index) {
    return nb::borrow<nb::object>(PySequence_Fast_GET_ITEM(seq.ptr(), index));
}

int64_t ring_py_i64(PyObject* item, const char* what, const char* label) {
    PyObject* index = PyNumber_Index(item);
    if (index == nullptr) {
        PyErr_Clear();
        throw std::invalid_argument(std::string(label) + ": " + what + " must be an integer");
    }
    const long long value = PyLong_AsLongLong(index);
    Py_DECREF(index);
    if (value == -1 && PyErr_Occurred()) {
        PyErr_Clear();
        throw std::invalid_argument(std::string(label) + ": " + what + " is out of range");
    }
    return static_cast<int64_t>(value);
}

uint64_t ring_py_u64(PyObject* item, const char* what, const char* label) {
    PyObject* index = PyNumber_Index(item);
    if (index == nullptr) {
        PyErr_Clear();
        throw std::invalid_argument(std::string(label) + ": " + what + " must be an integer");
    }
    const unsigned long long value = PyLong_AsUnsignedLongLong(index);
    Py_DECREF(index);
    if (value == static_cast<unsigned long long>(-1) && PyErr_Occurred()) {
        PyErr_Clear();
        throw std::invalid_argument(std::string(label) + ": " + what + " must be a non-negative 64-bit integer");
    }
    return static_cast<uint64_t>(value);
}

std::string ring_py_path(PyObject* item, const char* label) {
    PyObject* raw = PyOS_FSPath(item);
    if (raw == nullptr) {
        throw nb::python_error();
    }
    nb::object path_obj = nb::steal(raw);
    if (PyUnicode_Check(path_obj.ptr())) {
        Py_ssize_t length = 0;
        const char* data = PyUnicode_AsUTF8AndSize(path_obj.ptr(), &length);
        if (data == nullptr) {
            throw nb::python_error();
        }
        return std::string(data, static_cast<size_t>(length));
    }
    if (PyBytes_Check(path_obj.ptr())) {
        char* data = nullptr;
        Py_ssize_t length = 0;
        if (PyBytes_AsStringAndSize(path_obj.ptr(), &data, &length) < 0) {
            throw nb::python_error();
        }
        return std::string(data, static_cast<size_t>(length));
    }
    throw std::invalid_argument(std::string(label) + ": paths must be str, bytes or path-like");
}

std::vector<openfocus::TiffFrameSpec> ring_parse_tiff_specs(
    const nb::object& paths_obj, const nb::object& offsets_obj,
    const nb::object& byte_counts_obj, const nb::object& big_endian_obj,
    const nb::object& swap_rb_obj, const char* label,
    nb::object gain_normalize_obj,
    nb::object compressions_obj = nb::none(),
    nb::object rows_per_strip_obj = nb::none(),
    nb::object strip_offsets_obj = nb::none(),
    nb::object strip_byte_counts_obj = nb::none()
) {
    const std::string prefix = std::string(label) + ": ";
    nb::object paths = ring_as_sequence_fast(paths_obj, "paths must be a sequence");
    nb::object offsets = ring_as_sequence_fast(offsets_obj, "offsets must be a sequence");
    nb::object byte_counts = ring_as_sequence_fast(byte_counts_obj, "byte_counts must be a sequence");
    nb::object big_endian = ring_as_sequence_fast(big_endian_obj, "big_endian flags must be a sequence");
    nb::object swap_rb = ring_as_sequence_fast(swap_rb_obj, "swap_rb flags must be a sequence");
    const Py_ssize_t count = ring_seq_size(paths);
    if (count < 1 || count > 65536) {
        throw std::invalid_argument(prefix + "between 1 and 65536 TIFF frames required");
    }
    if (ring_seq_size(offsets) != count || ring_seq_size(byte_counts) != count
            || ring_seq_size(big_endian) != count || ring_seq_size(swap_rb) != count) {
        throw std::invalid_argument(prefix + "paths, offsets, byte_counts and flag lists must have equal length");
    }
    nb::object normalize_gain = nb::none();
    if (!gain_normalize_obj.is_none()) {
        normalize_gain = ring_as_sequence_fast(gain_normalize_obj, "gain normalize flags must be a sequence");
        if (ring_seq_size(normalize_gain) != count) {
            throw std::invalid_argument(prefix + "gain normalize flags must match frame count");
        }
    }
    nb::object compressions = nb::none();
    if (!compressions_obj.is_none()) {
        compressions = ring_as_sequence_fast(compressions_obj, "compressions must be a sequence");
        if (ring_seq_size(compressions) != count) {
            throw std::invalid_argument(prefix + "compressions must match frame count");
        }
    }
    nb::object rows_per_strip = nb::none();
    if (!rows_per_strip_obj.is_none()) {
        rows_per_strip = ring_as_sequence_fast(rows_per_strip_obj, "rows_per_strip must be a sequence");
        if (ring_seq_size(rows_per_strip) != count) {
            throw std::invalid_argument(prefix + "rows_per_strip must match frame count");
        }
    }
    if (strip_offsets_obj.is_none() != strip_byte_counts_obj.is_none()) {
        throw std::invalid_argument(prefix + "strip_offsets and strip_byte_counts must both be provided or both None");
    }
    nb::object strip_offsets = nb::none();
    nb::object strip_byte_counts = nb::none();
    if (!strip_offsets_obj.is_none()) {
        strip_offsets = ring_as_sequence_fast(strip_offsets_obj, "strip_offsets must be a sequence");
        strip_byte_counts = ring_as_sequence_fast(strip_byte_counts_obj, "strip_byte_counts must be a sequence");
        if (ring_seq_size(strip_offsets) != count || ring_seq_size(strip_byte_counts) != count) {
            throw std::invalid_argument(prefix + "strip_offsets and strip_byte_counts must match frame count");
        }
    }
    std::vector<openfocus::TiffFrameSpec> specs(static_cast<size_t>(count));
    for (Py_ssize_t i = 0; i < count; ++i) {
        openfocus::TiffFrameSpec& spec = specs[static_cast<size_t>(i)];
        spec.path = ring_py_path(ring_seq_item(paths, i).ptr(), label);
        spec.data_offset = ring_py_u64(ring_seq_item(offsets, i).ptr(), "data offset", label);
        spec.data_bytes = ring_py_u64(ring_seq_item(byte_counts, i).ptr(), "byte count", label);
        const int big = PyObject_IsTrue(ring_seq_item(big_endian, i).ptr());
        if (big < 0) {
            throw nb::python_error();
        }
        const int swap = PyObject_IsTrue(ring_seq_item(swap_rb, i).ptr());
        if (swap < 0) {
            throw nb::python_error();
        }
        spec.big_endian = big != 0;
        spec.swap_rb = swap != 0;
        if (!normalize_gain.is_none()) {
            const int norm = PyObject_IsTrue(ring_seq_item(normalize_gain, i).ptr());
            if (norm < 0) {
                throw nb::python_error();
            }
            spec.normalize_gain = norm != 0;
        }
        if (!compressions.is_none()) {
            const uint64_t comp = ring_py_u64(ring_seq_item(compressions, i).ptr(), "compression", label);
            if (comp > std::numeric_limits<uint16_t>::max()) {
                throw std::invalid_argument(prefix + "compression out of range");
            }
            spec.compression = static_cast<uint16_t>(comp);
        }
        if (!rows_per_strip.is_none()) {
            const uint64_t rps = ring_py_u64(ring_seq_item(rows_per_strip, i).ptr(), "rows_per_strip", label);
            spec.rows_per_strip = rps > std::numeric_limits<uint32_t>::max()
                ? std::numeric_limits<uint32_t>::max() : static_cast<uint32_t>(rps);
        }
        if (!strip_offsets.is_none()) {
            nb::object off_item = ring_seq_item(strip_offsets, i);
            nb::object cnt_item = ring_seq_item(strip_byte_counts, i);
            if (off_item.is_none() != cnt_item.is_none()) {
                throw std::invalid_argument(prefix + "per-frame strip_offsets and strip_byte_counts must both be set or None");
            }
            if (!off_item.is_none()) {
                nb::object frame_offs = ring_as_sequence_fast(off_item, "frame strip_offsets must be a sequence");
                nb::object frame_cnts = ring_as_sequence_fast(cnt_item, "frame strip_byte_counts must be a sequence");
                const Py_ssize_t n_strips = ring_seq_size(frame_offs);
                if (ring_seq_size(frame_cnts) != n_strips) {
                    throw std::invalid_argument(prefix + "per-frame strip_offsets and strip_byte_counts must have equal length");
                }
                spec.strip_offsets.reserve(static_cast<size_t>(n_strips));
                spec.strip_byte_counts.reserve(static_cast<size_t>(n_strips));
                for (Py_ssize_t s = 0; s < n_strips; ++s) {
                    spec.strip_offsets.push_back(
                        ring_py_u64(ring_seq_item(frame_offs, s).ptr(), "strip offset", label));
                    spec.strip_byte_counts.push_back(
                        ring_py_u64(ring_seq_item(frame_cnts, s).ptr(), "strip byte count", label));
                }
            }
        }
    }
    return specs;
}

template <typename NDArray>
void ring_validate_output(
    const NDArray& output, int64_t out_h, int64_t out_w,
    bool u8, const char* label
) {
    const std::string prefix = std::string(label) + ": ";
    const auto out_dtype = u8 ? nb::dtype<uint8_t>() : nb::dtype<float>();
    if (output.dtype() != out_dtype || output.ndim() != 3
            || output.shape(0) != static_cast<size_t>(out_h)
            || output.shape(1) != static_cast<size_t>(out_w)
            || output.shape(2) != 3) {
        throw std::invalid_argument(prefix + "output must be (out_h, out_w, 3) with uint8/uint16 frame dtype");
    }
    if (output.stride(2) != 1 || output.stride(1) != 3
            || output.stride(0) != out_w * 3) {
        throw std::invalid_argument(prefix + "output must be contiguous RGB");
    }
    if (!u8 && !naturally_aligned<float>(output.data())) {
        throw std::invalid_argument(prefix + "uint16 inputs and float output must be naturally aligned");
    }
}

uint16_t* ring_validate_winner(
    const nb::object& winner_obj, int64_t out_h, int64_t out_w, const char* label
) {
    if (winner_obj.is_none()) {
        return nullptr;
    }
    const std::string prefix = std::string(label) + ": ";
    auto win_arr = nb::cast<U16_2D>(winner_obj);
    if (win_arr.ndim() != 2
            || static_cast<int64_t>(win_arr.shape(0)) != out_h
            || static_cast<int64_t>(win_arr.shape(1)) != out_w
            || win_arr.stride(1) != 1 || win_arr.stride(0) != out_w) {
        throw std::invalid_argument(prefix + "winner must be contiguous (out_h, out_w) uint16");
    }
    return win_arr.data();
}

nb::dict of_fuse_openfocus_c_ring_py(
    ConstAnyCpuArray frames, ConstAnyCpuArray matrices, ConstAnyCpuArray gains,
    ConstAnyCpuArray wtab, AnyCpuArray output,
    int64_t out_h, int64_t out_w, double smoothing,
    int num_slots, int producer_workers, int fuse_threads,
    bool allow_simd, int64_t cancel_at,
    nb::object winner_obj, int64_t q0, int64_t t0, int64_t fc0
) {
    const bool u8 = frames.dtype() == nb::dtype<uint8_t>();
    if ((!u8 && frames.dtype() != nb::dtype<uint16_t>())) {
        throw std::invalid_argument("openfocus_c ring: uint8 or uint16 RGB frames required");
    }
    if (frames.ndim() != 4 || frames.shape(0) < 1 || frames.shape(1) < 1
            || frames.shape(2) < 1 || frames.shape(3) != 3) {
        throw std::invalid_argument("openfocus_c ring: frames must be (N, H, W, 3)");
    }
    const size_t num_frames = frames.shape(0);
    const int64_t height = static_cast<int64_t>(frames.shape(1));
    const int64_t width = static_cast<int64_t>(frames.shape(2));
    if (frames.stride(3) != 1 || frames.stride(2) != 3
            || frames.stride(1) != width * 3 || frames.stride(0) != height * width * 3) {
        throw std::invalid_argument("openfocus_c ring: frames must be contiguous RGB");
    }
    if (out_h <= 0 || out_w <= 0) {
        throw std::invalid_argument("openfocus_c ring: output dimensions must be positive");
    }
    if (num_slots <= 0) {
        throw std::invalid_argument("openfocus_c ring: num_slots must be positive");
    }
    ring_validate_output(output, out_h, out_w, u8, "openfocus_c ring");
    if (!u8 && !naturally_aligned<uint16_t>(frames.data())) {
        throw std::invalid_argument("openfocus_c ring: uint16 inputs and float output must be naturally aligned");
    }
    uint16_t* winner = ring_validate_winner(winner_obj, out_h, out_w, "openfocus_c ring");

    const std::vector<double> minv = ring_build_inverse_matrices(matrices, num_frames, "openfocus_c ring");
    const std::vector<float> gains3 = ring_build_gains_rgb(gains, num_frames, "openfocus_c ring");
    ring_validate_weight_table(wtab, u8, "openfocus_c ring");

    const int itemsize = u8 ? 1 : 2;
    openfocus::OpenFocusCRingSummary summary;
    {
        nb::gil_scoped_release release;
        summary = openfocus::of_fuse_openfocus_c_ring_cpp(
            static_cast<const uint8_t*>(frames.data()), itemsize, num_frames,
            height, width, minv.data(), gains3.data(), wtab.data(),
            static_cast<uint8_t*>(output.data()), winner, out_h, out_w,
            smoothing, static_cast<size_t>(num_slots), producer_workers,
            fuse_threads, allow_simd, cancel_at, q0, t0, fc0);
    }
    return ring_summary_dict(summary.consumed, summary.allocated_bytes,
                             summary.order_ok, summary.checksum_ok, summary.cancelled);
}

nb::dict of_fuse_openfocus_a_ring_py(
    ConstAnyCpuArray frames, ConstAnyCpuArray matrices, ConstAnyCpuArray gains,
    ConstAnyCpuArray wtab, AnyCpuArray output,
    int64_t out_h, int64_t out_w, int radius, double blend_smoothing,
    int num_slots, int producer_workers, int fuse_threads,
    bool allow_simd, int64_t cancel_at
) {
    const bool u8 = frames.dtype() == nb::dtype<uint8_t>();
    if ((!u8 && frames.dtype() != nb::dtype<uint16_t>())) {
        throw std::invalid_argument("openfocus_a ring: uint8 or uint16 RGB frames required");
    }
    if (frames.ndim() != 4 || frames.shape(0) < 1 || frames.shape(1) < 1
            || frames.shape(2) < 1 || frames.shape(3) != 3) {
        throw std::invalid_argument("openfocus_a ring: frames must be (N, H, W, 3)");
    }
    const size_t num_frames = frames.shape(0);
    const int64_t height = static_cast<int64_t>(frames.shape(1));
    const int64_t width = static_cast<int64_t>(frames.shape(2));
    if (frames.stride(3) != 1 || frames.stride(2) != 3
            || frames.stride(1) != width * 3 || frames.stride(0) != height * width * 3) {
        throw std::invalid_argument("openfocus_a ring: frames must be contiguous RGB");
    }
    if (out_h <= 0 || out_w <= 0) {
        throw std::invalid_argument("openfocus_a ring: output dimensions must be positive");
    }
    if (radius <= 0) {
        throw std::invalid_argument("openfocus_a ring: radius must be positive");
    }
    if (num_slots <= 0) {
        throw std::invalid_argument("openfocus_a ring: num_slots must be positive");
    }
    ring_validate_output(output, out_h, out_w, u8, "openfocus_a ring");
    if (!u8 && !naturally_aligned<uint16_t>(frames.data())) {
        throw std::invalid_argument("openfocus_a ring: uint16 inputs and float output must be naturally aligned");
    }

    const std::vector<double> minv = ring_build_inverse_matrices(matrices, num_frames, "openfocus_a ring");
    const std::vector<float> gains3 = ring_build_gains_rgb(gains, num_frames, "openfocus_a ring");
    ring_validate_weight_table(wtab, u8, "openfocus_a ring");

    const int itemsize = u8 ? 1 : 2;
    openfocus::OpenFocusARingSummary summary;
    {
        nb::gil_scoped_release release;
        summary = openfocus::of_fuse_openfocus_a_ring_cpp(
            static_cast<const uint8_t*>(frames.data()), itemsize, num_frames,
            height, width, minv.data(), gains3.data(), wtab.data(),
            static_cast<uint8_t*>(output.data()), out_h, out_w,
            radius, blend_smoothing, static_cast<size_t>(num_slots),
            producer_workers, fuse_threads, allow_simd, cancel_at);
    }
    return ring_summary_dict(summary.consumed, summary.allocated_bytes,
                             summary.order_ok, summary.checksum_ok, summary.cancelled);
}

nb::dict of_fuse_openfocus_c_tiff_ring_impl_py(
    const std::vector<openfocus::TiffFrameSpec>& specs,
    int64_t in_h, int64_t in_w, int itemsize,
    const ConstAnyCpuArray& matrices, const ConstAnyCpuArray& gains,
    const ConstAnyCpuArray& wtab, const AnyCpuArray& output,
    int64_t out_h, int64_t out_w, double smoothing,
    int num_slots, int producer_workers, int fuse_threads,
    bool allow_simd, int64_t cancel_at,
    const nb::object& winner_obj, int64_t q0, int64_t t0, int64_t fc0,
    int warp_threads, nb::object on_frame_obj = nb::none()
) {
    const size_t num_frames = specs.size();
    if (itemsize != 1 && itemsize != 2) {
        throw std::invalid_argument("openfocus_c tiff ring: uint8 or uint16 RGB frames required");
    }
    if (num_frames == 0 || num_frames > 65536u) {
        throw std::invalid_argument("openfocus_c tiff ring: between 1 and 65536 frames required");
    }
    if (in_h <= 0 || in_w <= 0 || out_h <= 0 || out_w <= 0) {
        throw std::invalid_argument("openfocus_c tiff ring: invalid image geometry");
    }
    if (num_slots <= 0) {
        throw std::invalid_argument("openfocus_c tiff ring: num_slots must be positive");
    }
    const bool u8 = itemsize == 1;
    ring_validate_output(output, out_h, out_w, u8, "openfocus_c tiff ring");
    uint16_t* winner = ring_validate_winner(winner_obj, out_h, out_w, "openfocus_c tiff ring");
    const std::vector<double> minv = ring_build_inverse_matrices(
        matrices, num_frames, "openfocus_c tiff ring");
    const std::vector<float> gains3 = ring_build_gains_rgb(
        gains, num_frames, "openfocus_c tiff ring");
    ring_validate_weight_table(wtab, u8, "openfocus_c tiff ring");

    std::function<bool(size_t)> on_frame_cb;
    if (!on_frame_obj.is_none()) {
        on_frame_cb = [&on_frame_obj](size_t done) -> bool {
            nb::gil_scoped_acquire gil;
            return nb::cast<bool>(on_frame_obj(done));
        };
    }

    openfocus::OpenFocusCRingSummary summary;
    {
        nb::gil_scoped_release release;
        summary = openfocus::of_fuse_openfocus_c_tiff_ring_cpp(
            specs.data(), itemsize, num_frames, in_h, in_w,
            minv.data(), gains3.data(), wtab.data(),
            static_cast<uint8_t*>(output.data()), winner, out_h, out_w,
            smoothing, static_cast<size_t>(num_slots), producer_workers,
            fuse_threads, allow_simd, cancel_at, q0, t0, fc0, warp_threads,
            on_frame_cb);
    }
    return ring_summary_dict(summary.consumed, summary.allocated_bytes,
                             summary.order_ok, summary.checksum_ok, summary.cancelled);
}

nb::dict of_fuse_openfocus_c_tiff_ring_py(
    const nb::object& paths_obj, const nb::object& offsets_obj,
    const nb::object& byte_counts_obj, const nb::object& big_endian_obj,
    const nb::object& swap_rb_obj,
    int64_t in_h, int64_t in_w, int itemsize,
    ConstAnyCpuArray matrices, ConstAnyCpuArray gains,
    ConstAnyCpuArray wtab, AnyCpuArray output,
    int64_t out_h, int64_t out_w, double smoothing,
    int num_slots, int producer_workers, int fuse_threads,
    bool allow_simd, int64_t cancel_at,
    nb::object winner_obj, int64_t q0, int64_t t0, int64_t fc0,
    nb::object gain_normalize_obj, int warp_threads,
    nb::object on_frame_obj = nb::none(),
    nb::object compressions_obj = nb::none(),
    nb::object rows_per_strip_obj = nb::none(),
    nb::object strip_offsets_obj = nb::none(),
    nb::object strip_byte_counts_obj = nb::none()
) {
    const auto specs = ring_parse_tiff_specs(
        paths_obj, offsets_obj, byte_counts_obj, big_endian_obj, swap_rb_obj,
        "openfocus_c tiff ring", gain_normalize_obj,
        compressions_obj, rows_per_strip_obj, strip_offsets_obj, strip_byte_counts_obj);
    return of_fuse_openfocus_c_tiff_ring_impl_py(
        specs, in_h, in_w, itemsize, matrices, gains, wtab, output,
        out_h, out_w, smoothing, num_slots, producer_workers, fuse_threads,
        allow_simd, cancel_at, winner_obj, q0, t0, fc0, warp_threads, on_frame_obj);
}

nb::dict of_fuse_openfocus_c_tiff_ring_grouped_py(
    const nb::object& tiff_specs_obj, const nb::object& geometry_obj,
    ConstAnyCpuArray matrices, ConstAnyCpuArray gains,
    ConstAnyCpuArray wtab, AnyCpuArray output, const nb::object& out_shape_obj,
    double smoothing, int num_slots, int producer_workers, int fuse_threads,
    bool allow_simd, int64_t cancel_at,
    nb::object winner_obj, int64_t q0, int64_t t0, int64_t fc0,
    nb::object gain_normalize_obj, int warp_threads,
    nb::object on_frame_obj = nb::none(),
    nb::object compressions_obj = nb::none(),
    nb::object rows_per_strip_obj = nb::none(),
    nb::object strip_offsets_obj = nb::none(),
    nb::object strip_byte_counts_obj = nb::none()
) {
    const char* label = "openfocus_c tiff ring";
    const std::string prefix = std::string(label) + ": ";
    nb::object spec_group = ring_as_sequence_fast(tiff_specs_obj, "tiff_specs must be a sequence");
    if (ring_seq_size(spec_group) != 5) {
        throw std::invalid_argument(prefix + "tiff_specs must be (paths, offsets, byte_counts, big_endian_flags, swap_rb_flags)");
    }
    const auto specs = ring_parse_tiff_specs(
        ring_seq_item(spec_group, 0), ring_seq_item(spec_group, 1),
        ring_seq_item(spec_group, 2), ring_seq_item(spec_group, 3),
        ring_seq_item(spec_group, 4), label, gain_normalize_obj,
        compressions_obj, rows_per_strip_obj, strip_offsets_obj, strip_byte_counts_obj);
    nb::object geometry = ring_as_sequence_fast(geometry_obj, "geometry must be a sequence");
    if (ring_seq_size(geometry) != 3) {
        throw std::invalid_argument(prefix + "geometry must be (in_h, in_w, itemsize)");
    }
    const int64_t in_h = ring_py_i64(ring_seq_item(geometry, 0).ptr(), "in_h", label);
    const int64_t in_w = ring_py_i64(ring_seq_item(geometry, 1).ptr(), "in_w", label);
    const int itemsize = static_cast<int>(ring_py_i64(ring_seq_item(geometry, 2).ptr(), "itemsize", label));
    nb::object out_shape = ring_as_sequence_fast(out_shape_obj, "out_shape must be a sequence");
    if (ring_seq_size(out_shape) != 2) {
        throw std::invalid_argument(prefix + "output shape must be (out_h, out_w)");
    }
    const int64_t out_h = ring_py_i64(ring_seq_item(out_shape, 0).ptr(), "out_h", label);
    const int64_t out_w = ring_py_i64(ring_seq_item(out_shape, 1).ptr(), "out_w", label);
    return of_fuse_openfocus_c_tiff_ring_impl_py(
        specs, in_h, in_w, itemsize, matrices, gains, wtab, output,
        out_h, out_w, smoothing, num_slots, producer_workers, fuse_threads,
        allow_simd, cancel_at, winner_obj, q0, t0, fc0, warp_threads, on_frame_obj);
}

nb::dict of_fuse_openfocus_a_tiff_ring_impl_py(
    const std::vector<openfocus::TiffFrameSpec>& specs,
    int64_t in_h, int64_t in_w, int itemsize,
    const ConstAnyCpuArray& matrices, const ConstAnyCpuArray& gains,
    const ConstAnyCpuArray& wtab, const AnyCpuArray& output,
    int64_t out_h, int64_t out_w, int radius, double blend_smoothing,
    int num_slots, int producer_workers, int fuse_threads,
    bool allow_simd, int64_t cancel_at, int warp_threads,
    nb::object on_frame_obj = nb::none()
) {
    const size_t num_frames = specs.size();
    if (itemsize != 1 && itemsize != 2) {
        throw std::invalid_argument("openfocus_a tiff ring: uint8 or uint16 RGB frames required");
    }
    if (num_frames == 0 || num_frames > 65536u) {
        throw std::invalid_argument("openfocus_a tiff ring: between 1 and 65536 frames required");
    }
    if (in_h <= 0 || in_w <= 0 || out_h <= 0 || out_w <= 0) {
        throw std::invalid_argument("openfocus_a tiff ring: invalid image geometry");
    }
    if (radius <= 0) {
        throw std::invalid_argument("openfocus_a tiff ring: radius must be positive");
    }
    if (num_slots <= 0) {
        throw std::invalid_argument("openfocus_a tiff ring: num_slots must be positive");
    }
    const bool u8 = itemsize == 1;
    ring_validate_output(output, out_h, out_w, u8, "openfocus_a tiff ring");
    const std::vector<double> minv = ring_build_inverse_matrices(
        matrices, num_frames, "openfocus_a tiff ring");
    const std::vector<float> gains3 = ring_build_gains_rgb(
        gains, num_frames, "openfocus_a tiff ring");
    ring_validate_weight_table(wtab, u8, "openfocus_a tiff ring");

    std::function<bool(size_t)> on_frame_cb;
    if (!on_frame_obj.is_none()) {
        on_frame_cb = [&on_frame_obj](size_t done) -> bool {
            nb::gil_scoped_acquire gil;
            return nb::cast<bool>(on_frame_obj(done));
        };
    }

    openfocus::OpenFocusARingSummary summary;
    {
        nb::gil_scoped_release release;
        summary = openfocus::of_fuse_openfocus_a_tiff_ring_cpp(
            specs.data(), itemsize, num_frames, in_h, in_w,
            minv.data(), gains3.data(), wtab.data(),
            static_cast<uint8_t*>(output.data()), out_h, out_w,
            radius, blend_smoothing, static_cast<size_t>(num_slots),
            producer_workers, fuse_threads, allow_simd, cancel_at, warp_threads,
            on_frame_cb);
    }
    return ring_summary_dict(summary.consumed, summary.allocated_bytes,
                             summary.order_ok, summary.checksum_ok, summary.cancelled);
}

nb::dict of_fuse_openfocus_a_tiff_ring_py(
    const nb::object& paths_obj, const nb::object& offsets_obj,
    const nb::object& byte_counts_obj, const nb::object& big_endian_obj,
    const nb::object& swap_rb_obj,
    int64_t in_h, int64_t in_w, int itemsize,
    ConstAnyCpuArray matrices, ConstAnyCpuArray gains,
    ConstAnyCpuArray wtab, AnyCpuArray output,
    int64_t out_h, int64_t out_w, int radius, double blend_smoothing,
    int num_slots, int producer_workers, int fuse_threads,
    bool allow_simd, int64_t cancel_at,
    nb::object gain_normalize_obj, int warp_threads,
    nb::object on_frame_obj = nb::none(),
    nb::object compressions_obj = nb::none(),
    nb::object rows_per_strip_obj = nb::none(),
    nb::object strip_offsets_obj = nb::none(),
    nb::object strip_byte_counts_obj = nb::none()
) {
    const auto specs = ring_parse_tiff_specs(
        paths_obj, offsets_obj, byte_counts_obj, big_endian_obj, swap_rb_obj,
        "openfocus_a tiff ring", gain_normalize_obj,
        compressions_obj, rows_per_strip_obj, strip_offsets_obj, strip_byte_counts_obj);
    return of_fuse_openfocus_a_tiff_ring_impl_py(
        specs, in_h, in_w, itemsize, matrices, gains, wtab, output,
        out_h, out_w, radius, blend_smoothing, num_slots, producer_workers,
        fuse_threads, allow_simd, cancel_at, warp_threads, on_frame_obj);
}

nb::dict of_fuse_openfocus_a_tiff_ring_grouped_py(
    const nb::object& tiff_specs_obj, const nb::object& geometry_obj,
    ConstAnyCpuArray matrices, ConstAnyCpuArray gains,
    ConstAnyCpuArray wtab, AnyCpuArray output, const nb::object& out_shape_obj,
    int64_t radius, double blend_smoothing,
    int num_slots, int producer_workers, int fuse_threads,
    bool allow_simd, int64_t cancel_at,
    nb::object gain_normalize_obj, int warp_threads,
    nb::object on_frame_obj = nb::none(),
    nb::object compressions_obj = nb::none(),
    nb::object rows_per_strip_obj = nb::none(),
    nb::object strip_offsets_obj = nb::none(),
    nb::object strip_byte_counts_obj = nb::none()
) {
    const char* label = "openfocus_a tiff ring";
    const std::string prefix = std::string(label) + ": ";
    nb::object spec_group = ring_as_sequence_fast(tiff_specs_obj, "tiff_specs must be a sequence");
    if (ring_seq_size(spec_group) != 5) {
        throw std::invalid_argument(prefix + "tiff_specs must be (paths, offsets, byte_counts, big_endian_flags, swap_rb_flags)");
    }
    const auto specs = ring_parse_tiff_specs(
        ring_seq_item(spec_group, 0), ring_seq_item(spec_group, 1),
        ring_seq_item(spec_group, 2), ring_seq_item(spec_group, 3),
        ring_seq_item(spec_group, 4), label, gain_normalize_obj,
        compressions_obj, rows_per_strip_obj, strip_offsets_obj, strip_byte_counts_obj);
    nb::object geometry = ring_as_sequence_fast(geometry_obj, "geometry must be a sequence");
    if (ring_seq_size(geometry) != 3) {
        throw std::invalid_argument(prefix + "geometry must be (in_h, in_w, itemsize)");
    }
    const int64_t in_h = ring_py_i64(ring_seq_item(geometry, 0).ptr(), "in_h", label);
    const int64_t in_w = ring_py_i64(ring_seq_item(geometry, 1).ptr(), "in_w", label);
    const int itemsize = static_cast<int>(ring_py_i64(ring_seq_item(geometry, 2).ptr(), "itemsize", label));
    nb::object out_shape = ring_as_sequence_fast(out_shape_obj, "out_shape must be a sequence");
    if (ring_seq_size(out_shape) != 2) {
        throw std::invalid_argument(prefix + "output shape must be (out_h, out_w)");
    }
    const int64_t out_h = ring_py_i64(ring_seq_item(out_shape, 0).ptr(), "out_h", label);
    const int64_t out_w = ring_py_i64(ring_seq_item(out_shape, 1).ptr(), "out_w", label);
    return of_fuse_openfocus_a_tiff_ring_impl_py(
        specs, in_h, in_w, itemsize, matrices, gains, wtab, output,
        out_h, out_w, radius, blend_smoothing, num_slots, producer_workers,
        fuse_threads, allow_simd, cancel_at, warp_threads, on_frame_obj);
}

void of_raw_undo_linear_balance_u16_py(
    ConstAnyCpuArray src, AnyCpuArray dst,
    float inv_r, float inv_g, float inv_b,
    float off_r, float off_g, float off_b,
    bool swap_rb, int num_threads
) {
    if (src.dtype() != nb::dtype<uint16_t>() || dst.dtype() != nb::dtype<uint16_t>()) {
        throw std::invalid_argument("undo linear balance: src and dst must be uint16");
    }
    if (src.ndim() != 3 || dst.ndim() != 3 || src.shape(2) != 3 || dst.shape(2) != 3) {
        throw std::invalid_argument("undo linear balance: src and dst must be (H, W, 3)");
    }
    const int64_t height = static_cast<int64_t>(src.shape(0));
    const int64_t width = static_cast<int64_t>(src.shape(1));
    if (height > 2147483647LL || width > 2147483647LL) {
        throw std::invalid_argument("undo linear balance: dimensions exceed int32 range");
    }
    if (dst.shape(0) != src.shape(0) || dst.shape(1) != src.shape(1)) {
        throw std::invalid_argument("undo linear balance: src and dst shapes must match");
    }
    if (src.stride(2) != 1 || src.stride(1) != 3 || src.stride(0) != width * 3
            || dst.stride(2) != 1 || dst.stride(1) != 3 || dst.stride(0) != width * 3) {
        throw std::invalid_argument("undo linear balance: src and dst must be contiguous");
    }
    if (height > 0 && width > 0
            && (!naturally_aligned<uint16_t>(src.data())
                || !naturally_aligned<uint16_t>(dst.data()))) {
        throw std::invalid_argument("undo linear balance: uint16 arrays must be naturally aligned");
    }
    {
        nb::gil_scoped_release release;
        openfocus::of_raw_undo_linear_balance_u16_cpp(
            static_cast<const uint16_t*>(src.data()),
            static_cast<uint16_t*>(dst.data()),
            static_cast<int32_t>(height), static_cast<int32_t>(width),
            inv_r, inv_g, inv_b, off_r, off_g, off_b, swap_rb, num_threads);
    }
}

}  // namespace

namespace openfocus {

void register_pipeline_bindings(nb::module_& m) {
    m.def("of_ring_self_test_cpp", &of_ring_self_test_cpp_py,
          nb::arg("num_frames"), nb::arg("num_slots"), nb::arg("num_workers"),
          nb::arg("slot_bytes"), nb::arg("cancel_at") = -1, nb::arg("fail_at") = -1);
    m.def("of_ring_warp_gain_stack_cpp", &of_ring_warp_gain_stack_cpp_py,
          nb::arg("frames").noconvert(), nb::arg("matrices").noconvert(),
          nb::arg("gains").noconvert(), nb::arg("wtab").noconvert(),
          nb::arg("output").noconvert(), nb::arg("out_h"), nb::arg("out_w"),
          nb::arg("num_slots") = 3, nb::arg("num_workers") = 4,
          nb::arg("allow_simd") = true, nb::arg("cancel_at") = -1);
    m.def("of_fuse_openfocus_c_ring", &of_fuse_openfocus_c_ring_py,
          nb::arg("frames").noconvert(), nb::arg("matrices").noconvert(),
          nb::arg("gains").noconvert(), nb::arg("wtab").noconvert(),
          nb::arg("output").noconvert(), nb::arg("out_h"), nb::arg("out_w"),
          nb::arg("smoothing") = 2.4,
          nb::arg("num_slots") = 3, nb::arg("producer_workers") = 4,
          nb::arg("fuse_threads") = 1, nb::arg("allow_simd") = true,
          nb::arg("cancel_at") = -1, nb::arg("winner").none().noconvert() = nb::none(),
          nb::arg("q0") = -1, nb::arg("t0") = -1, nb::arg("fc0") = -1);
    m.def("of_fuse_openfocus_a_ring", &of_fuse_openfocus_a_ring_py,
          nb::arg("frames").noconvert(), nb::arg("matrices").noconvert(),
          nb::arg("gains").noconvert(), nb::arg("wtab").noconvert(),
          nb::arg("output").noconvert(), nb::arg("out_h"), nb::arg("out_w"),
          nb::arg("radius"), nb::arg("blend_smoothing") = 4.0,
          nb::arg("num_slots") = 3, nb::arg("producer_workers") = 4,
          nb::arg("fuse_threads") = 1, nb::arg("allow_simd") = true,
          nb::arg("cancel_at") = -1);
    m.def("of_fuse_openfocus_c_tiff_ring", &of_fuse_openfocus_c_tiff_ring_py,
          nb::arg("paths"), nb::arg("offsets"), nb::arg("byte_counts"),
          nb::arg("big_endian_flags"), nb::arg("swap_rb_flags"),
          nb::arg("in_h"), nb::arg("in_w"), nb::arg("itemsize"),
          nb::arg("matrices").noconvert(), nb::arg("gains").noconvert(),
          nb::arg("wtab").noconvert(), nb::arg("output").noconvert(),
          nb::arg("out_h"), nb::arg("out_w"), nb::arg("smoothing") = 2.4,
          nb::arg("num_slots") = 3, nb::arg("producer_workers") = 4,
          nb::arg("fuse_threads") = 1, nb::arg("allow_simd") = true,
          nb::arg("cancel_at") = -1, nb::arg("winner").none().noconvert() = nb::none(),
          nb::arg("q0") = -1, nb::arg("t0") = -1, nb::arg("fc0") = -1,
          nb::arg("gain_normalize_flags").none().noconvert() = nb::none(),
          nb::arg("warp_threads") = 1, nb::arg("on_frame") = nb::none(),
          nb::arg("compressions") = nb::none(), nb::arg("rows_per_strip") = nb::none(),
          nb::arg("strip_offsets") = nb::none(), nb::arg("strip_byte_counts") = nb::none());
    m.def("of_fuse_openfocus_c_tiff_ring", &of_fuse_openfocus_c_tiff_ring_grouped_py,
          nb::arg("tiff_specs"), nb::arg("geometry"),
          nb::arg("matrices").noconvert(), nb::arg("gains").noconvert(),
          nb::arg("wtab").noconvert(), nb::arg("output").noconvert(),
          nb::arg("out_shape"), nb::arg("smoothing") = 2.4,
          nb::arg("num_slots") = 3, nb::arg("producer_workers") = 4,
          nb::arg("fuse_threads") = 1, nb::arg("allow_simd") = true,
          nb::arg("cancel_at") = -1, nb::arg("winner").none().noconvert() = nb::none(),
          nb::arg("q0") = -1, nb::arg("t0") = -1, nb::arg("fc0") = -1,
          nb::arg("gain_normalize_flags").none().noconvert() = nb::none(),
          nb::arg("warp_threads") = 1, nb::arg("on_frame") = nb::none(),
          nb::arg("compressions") = nb::none(), nb::arg("rows_per_strip") = nb::none(),
          nb::arg("strip_offsets") = nb::none(), nb::arg("strip_byte_counts") = nb::none());
    m.def("of_fuse_openfocus_a_tiff_ring", &of_fuse_openfocus_a_tiff_ring_py,
          nb::arg("paths"), nb::arg("offsets"), nb::arg("byte_counts"),
          nb::arg("big_endian_flags"), nb::arg("swap_rb_flags"),
          nb::arg("in_h"), nb::arg("in_w"), nb::arg("itemsize"),
          nb::arg("matrices").noconvert(), nb::arg("gains").noconvert(),
          nb::arg("wtab").noconvert(), nb::arg("output").noconvert(),
          nb::arg("out_h"), nb::arg("out_w"),
          nb::arg("radius"), nb::arg("blend_smoothing") = 4.0,
          nb::arg("num_slots") = 3, nb::arg("producer_workers") = 4,
          nb::arg("fuse_threads") = 1, nb::arg("allow_simd") = true,
          nb::arg("cancel_at") = -1,
          nb::arg("gain_normalize_flags").none().noconvert() = nb::none(),
          nb::arg("warp_threads") = 1, nb::arg("on_frame") = nb::none(),
          nb::arg("compressions") = nb::none(), nb::arg("rows_per_strip") = nb::none(),
          nb::arg("strip_offsets") = nb::none(), nb::arg("strip_byte_counts") = nb::none());
    m.def("of_fuse_openfocus_a_tiff_ring", &of_fuse_openfocus_a_tiff_ring_grouped_py,
          nb::arg("tiff_specs"), nb::arg("geometry"),
          nb::arg("matrices").noconvert(), nb::arg("gains").noconvert(),
          nb::arg("wtab").noconvert(), nb::arg("output").noconvert(),
          nb::arg("out_shape"), nb::arg("radius"), nb::arg("blend_smoothing") = 4.0,
          nb::arg("num_slots") = 3, nb::arg("producer_workers") = 4,
          nb::arg("fuse_threads") = 1, nb::arg("allow_simd") = true,
          nb::arg("cancel_at") = -1,
          nb::arg("gain_normalize_flags").none().noconvert() = nb::none(),
          nb::arg("warp_threads") = 1, nb::arg("on_frame") = nb::none(),
          nb::arg("compressions") = nb::none(), nb::arg("rows_per_strip") = nb::none(),
          nb::arg("strip_offsets") = nb::none(), nb::arg("strip_byte_counts") = nb::none());
    m.def("of_raw_undo_linear_balance_u16", &of_raw_undo_linear_balance_u16_py,
          nb::arg("src").noconvert(), nb::arg("dst").noconvert(),
          nb::arg("inv_r"), nb::arg("inv_g"), nb::arg("inv_b"),
          nb::arg("off_r"), nb::arg("off_g"), nb::arg("off_b"),
          nb::arg("swap_rb"), nb::arg("num_threads") = 0);
}

}  // namespace openfocus
