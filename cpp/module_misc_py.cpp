#include "module_bindings.hpp"

#include <nanobind/stl/list.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/tuple.h>
#include <nanobind/stl/vector.h>

#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <optional>
#include <stdexcept>
#include <vector>

#include "background_area.hpp"
#include "bayer_ahd.hpp"
#include "misc_kernels.hpp"
#include "openfocus_ab.hpp"
#include "openfocus_pipeline.hpp"
#include "raw_kernels.hpp"
#include "sensor_cleanup.hpp"

namespace nb = nanobind;

namespace {

using openfocus::AnyCpuArray;
using openfocus::ConstAnyCpuArray;
using openfocus::make_array_view;

template <typename NDArray>
openfocus::ArrayView make_raw_array_view(const NDArray& arr) {
    if (arr.dtype() == nb::dtype<int16_t>()) {
        openfocus::ArrayView view{};
        view.data = const_cast<void*>(static_cast<const void*>(arr.data()));
        view.ndim = static_cast<int>(arr.ndim());
        if (view.ndim < 1 || view.ndim > 3) {
            throw std::invalid_argument("Unsupported array ndim");
        }
        for (int i = 0; i < view.ndim; ++i) {
            view.shape[i] = static_cast<int64_t>(arr.shape(i));
            view.stride[i] = static_cast<int64_t>(arr.stride(i));
        }
        view.itemsize = 2;
        view.is_signed = true;
        view.is_float = false;
        return view;
    }
    return openfocus::make_array_view(arr);
}

void of_raw_bayer_luma_full_prepare_py(
        ConstAnyCpuArray vis,
        AnyCpuArray chroma_half,
        AnyCpuArray g_full,
        ConstAnyCpuArray lut_g0,
        ConstAnyCpuArray lut_g1,
        int rr, int rc, int g0r, int g0c, int g1r, int g1c, int br, int bc,
        double blk_r, double blk_g0, double blk_g1, double blk_b,
        double white_val, double wb_r, double wb_b, double exp_shift,
        int num_threads) {
    const auto vv = make_raw_array_view(vis);
    const auto cv = make_raw_array_view(chroma_half);
    const auto gv = make_raw_array_view(g_full);
    const auto l0 = make_raw_array_view(lut_g0);
    const auto l1 = make_raw_array_view(lut_g1);
    nb::gil_scoped_release release;
    openfocus::of_raw_bayer_luma_full_prepare(
        vv, cv, gv, l0, l1,
        rr, rc, g0r, g0c, g1r, g1c, br, bc,
        blk_r, blk_g0, blk_g1, blk_b, white_val, wb_r, wb_b, exp_shift, num_threads);
}

void of_raw_bayer_luma_full_apply_py(
        ConstAnyCpuArray g_full,
        ConstAnyCpuArray chroma_full,
        ConstAnyCpuArray srgb_lut,
        AnyCpuArray out,
        int num_threads) {
    const auto gv = make_raw_array_view(g_full);
    const auto cv = make_raw_array_view(chroma_full);
    const auto lv = make_raw_array_view(srgb_lut);
    const auto ov = make_raw_array_view(out);
    nb::gil_scoped_release release;
    openfocus::of_raw_bayer_luma_full_apply(gv, cv, lv, ov, num_threads);
}

void of_table_rows_py(ConstAnyCpuArray image, ConstAnyCpuArray table, AnyCpuArray output,
                      int64_t start, int64_t stop) {
    const auto iv = make_array_view(image);
    const auto tv = make_array_view(table);
    const auto ov = make_array_view(output);
    nb::gil_scoped_release release;
    openfocus::of_table_rows_cpp(iv, tv, ov, start, stop);
}

void of_fill_half_axis_py(
    int64_t source_length,
    nb::ndarray<int64_t, nb::ndim<2>, nb::c_contig, nb::device::cpu> indices,
    nb::ndarray<float, nb::ndim<2>, nb::c_contig, nb::device::cpu> weights,
    nb::ndarray<int64_t, nb::ndim<1>, nb::c_contig, nb::device::cpu> counts
) {
    if (indices.shape(1) != 8 || weights.shape(1) != 8
            || indices.shape(0) != weights.shape(0)
            || indices.shape(0) != counts.shape(0)) {
        throw std::invalid_argument("Invalid half axis plan buffers");
    }
    const int64_t target_length = static_cast<int64_t>(indices.shape(0));
    nb::gil_scoped_release release;
    openfocus::of_fill_half_axis_cpp(
        source_length, target_length, indices.data(), weights.data(), counts.data());
}

void of_fill_linear_axis_py(
    int64_t source_length,
    nb::ndarray<int64_t, nb::ndim<2>, nb::c_contig, nb::device::cpu> indices,
    nb::ndarray<float, nb::ndim<2>, nb::c_contig, nb::device::cpu> weights,
    nb::ndarray<int64_t, nb::ndim<1>, nb::c_contig, nb::device::cpu> counts
) {
    if (indices.shape(1) != 2 || weights.shape(1) != 2
            || indices.shape(0) != weights.shape(0)
            || indices.shape(0) != counts.shape(0)) {
        throw std::invalid_argument("Invalid linear axis plan buffers");
    }
    const int64_t target_length = static_cast<int64_t>(indices.shape(0));
    nb::gil_scoped_release release;
    openfocus::of_fill_linear_axis_cpp(
        source_length, target_length, indices.data(), weights.data(), counts.data());
}

double of_exposure_mean_py(ConstAnyCpuArray image, bool normalize_uint16, int num_threads) {
    const auto iv = make_array_view(image);
    nb::gil_scoped_release release;
    return openfocus::of_exposure_mean_cpp(iv, normalize_uint16, num_threads);
}

std::tuple<double, double, double> of_exposure_u16_rgb_sums_py(
    nb::ndarray<const uint16_t, nb::ndim<3>, nb::device::cpu> image
) {
    const auto view = make_array_view(image);
    if (view.shape[2] < 3) {
        throw std::invalid_argument("Expected at least three color channels");
    }
    double sums[3] = {};
    nb::gil_scoped_release release;
    openfocus::of_exposure_u16_rgb_sums_cpp(view, sums);
    return {sums[0], sums[1], sums[2]};
}

void of_apply_exposure_gain_py(ConstAnyCpuArray image, AnyCpuArray output, float gain,
                               int64_t start, int64_t stop, int num_threads) {
    const auto iv = make_array_view(image);
    const auto ov = make_array_view(output);
    nb::gil_scoped_release release;
    openfocus::of_apply_exposure_gain_cpp(iv, ov, gain, start, stop, num_threads);
}

void of_quantize_output_py(ConstAnyCpuArray src, AnyCpuArray dst, bool is_16bit, int num_threads) {
    const auto sv = make_array_view(src);
    const auto dv = make_array_view(dst);
    nb::gil_scoped_release release;
    openfocus::of_quantize_output_cpp(sv, dv, is_16bit, num_threads);
}

void of_tile_accumulate_py(AnyCpuArray acc, AnyCpuArray weight_acc,
                           ConstAnyCpuArray tile, ConstAnyCpuArray weight2d,
                           int64_t x0, int64_t y0, int num_threads) {
    const auto av = make_array_view(acc);
    const auto wav = make_array_view(weight_acc);
    const auto tv = make_array_view(tile);
    const auto w2v = make_array_view(weight2d);
    nb::gil_scoped_release release;
    openfocus::of_tile_accumulate_cpp(av, wav, tv, w2v, x0, y0, num_threads);
}

void of_tile_finalize_py(ConstAnyCpuArray acc, ConstAnyCpuArray weight_acc,
                         AnyCpuArray out, int64_t start, int64_t stop) {
    const auto av = make_array_view(acc);
    const auto wav = make_array_view(weight_acc);
    const auto ov = make_array_view(out);
    nb::gil_scoped_release release;
    openfocus::of_tile_finalize_cpp(av, wav, ov, start, stop);
}

void pack_png_scanlines_py(ConstAnyCpuArray src, AnyCpuArray dst, int num_threads) {
    const auto sv = make_array_view(src);
    const auto dv = make_array_view(dst);
    nb::gil_scoped_release release;
    openfocus::pack_png_scanlines_cpp(sv, dv, num_threads);
}

void of_develop_linear_u16_py(
    ConstAnyCpuArray src,
    AnyCpuArray dst,
    nb::ndarray<const float, nb::shape<3>, nb::c_contig, nb::device::cpu> scale,
    nb::ndarray<const float, nb::shape<3, 3>, nb::c_contig, nb::device::cpu> matrix,
    int64_t y_start,
    int64_t y_stop,
    bool src_is_bgr,
    bool dst_is_bgr,
    int num_threads
) {
    const auto sv = make_array_view(src);
    const auto dv = make_array_view(dst);
    const int64_t height = sv.shape[0];
    const int64_t stop = y_stop < 0 ? height : y_stop;
    float scale_copy[3];
    float matrix_copy[9];
    std::memcpy(scale_copy, scale.data(), sizeof(scale_copy));
    std::memcpy(matrix_copy, matrix.data(), sizeof(matrix_copy));
    nb::gil_scoped_release release;
    openfocus::of_develop_linear_u16_cpp(
        sv, dv, scale_copy, matrix_copy, y_start, stop, src_is_bgr, dst_is_bgr, num_threads);
}

void of_lut_swap_bgr_u16_py(
    ConstAnyCpuArray src,
    AnyCpuArray dst,
    nb::ndarray<const uint16_t, nb::shape<65536>, nb::c_contig, nb::device::cpu> lut,
    int64_t y_start,
    int64_t y_stop,
    int num_threads
) {
    const auto sv = make_array_view(src);
    const auto dv = make_array_view(dst);
    const int64_t height = sv.shape[0];
    const int64_t stop = y_stop < 0 ? height : y_stop;
    const uint16_t* lut_ptr = lut.data();
    nb::gil_scoped_release release;
    openfocus::of_lut_swap_bgr_u16_cpp(sv, dv, lut_ptr, y_start, stop, num_threads);
}

bool bayer_ahd_linear_u16_py(
    nb::ndarray<const uint16_t, nb::ndim<2>, nb::device::cpu> raw,
    nb::ndarray<const int32_t, nb::shape<2, 2>, nb::c_contig, nb::device::cpu> color,
    nb::ndarray<const uint16_t, nb::shape<2, 2>, nb::c_contig, nb::device::cpu> black,
    nb::ndarray<const float, nb::shape<3, 3>, nb::c_contig, nb::device::cpu> rgb_cam,
    nb::ndarray<const float, nb::shape<65536>, nb::c_contig, nb::device::cpu> cube_root,
    int flip,
    nb::ndarray<uint16_t, nb::ndim<3>, nb::c_contig, nb::device::cpu> out,
    int num_threads,
    std::optional<nb::ndarray<const float, nb::shape<2, 2>, nb::c_contig, nb::device::cpu>> scale
) {
    const int64_t height = static_cast<int64_t>(raw.shape(0));
    const int64_t width = static_cast<int64_t>(raw.shape(1));
    if (height < openfocus::kBayerAhdMinSize || width < openfocus::kBayerAhdMinSize
        || height > INT32_MAX / 4 || width > INT32_MAX / 4 || raw.stride(1) != 1
        || raw.stride(0) < width) {
        throw std::invalid_argument("Bayer AHD needs a row-major mosaic of at least 16x16");
    }
    const bool transposed = (flip & 4) != 0;
    if (flip < 0 || flip > 7 || out.shape(2) != 3
        || static_cast<int64_t>(out.shape(0)) != (transposed ? width : height)
        || static_cast<int64_t>(out.shape(1)) != (transposed ? height : width)) {
        throw std::invalid_argument("Bayer AHD output must be (H, W, 3), or (W, H, 3) when transposed");
    }
    openfocus::BayerAhdLayout layout{};
    int greens = 0;
    for (int i = 0; i < 2; ++i) {
        for (int j = 0; j < 2; ++j) {
            const int c = color.data()[i * 2 + j];
            if (c < 0 || c > 2) {
                throw std::invalid_argument("Bayer AHD colours must be 0, 1 or 2");
            }
            greens += c == 1;
            layout.color[i][j] = c;
            layout.black[i][j] = black.data()[i * 2 + j];
            if (scale) {
                const float s = scale->data()[i * 2 + j];
                if (!(s > 0.0f) || !std::isfinite(s)) {
                    throw std::invalid_argument("Bayer AHD scale must be positive and finite");
                }
                layout.scale[i][j] = s;
            }
        }
    }
    layout.scaled = scale.has_value();
    const auto& lc = layout.color;
    const bool greens_on_main = lc[0][0] == 1 && lc[1][1] == 1 && lc[0][1] + lc[1][0] == 2
                                && lc[0][1] != 1;
    const bool greens_on_anti = lc[0][1] == 1 && lc[1][0] == 1 && lc[0][0] + lc[1][1] == 2
                                && lc[0][0] != 1;
    if (greens != 2 || !(greens_on_main || greens_on_anti)) {
        throw std::invalid_argument("Bayer AHD needs a 2x2 pattern with one red, one blue and two greens");
    }
    float cam[3][3];
    for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 3; ++j) {
            cam[i][j] = rgb_cam.data()[i * 3 + j];
        }
    }
    const uint16_t* src = raw.data();
    const float* table = cube_root.data();
    const int64_t stride = static_cast<int64_t>(raw.stride(0));
    uint16_t* dst = out.data();
    nb::gil_scoped_release release;
    return openfocus::bayer_ahd_linear_u16(src, stride, static_cast<int>(height), static_cast<int>(width),
                                    layout, cam, table, flip, dst, num_threads);
}

void of_u16_to_display_u8_py(
    ConstAnyCpuArray src, AnyCpuArray dst, bool bgr_rev, int num_threads
) {
    const auto sv = make_array_view(src);
    const auto dv = make_array_view(dst);
    nb::gil_scoped_release release;
    openfocus::of_u16_to_display_u8_cpp(sv, dv, bgr_rev, num_threads);
}

void of_float_to_display_u8_py(
    ConstAnyCpuArray src, AnyCpuArray dst, int num_threads
) {
    const auto sv = make_array_view(src);
    const auto dv = make_array_view(dst);
    nb::gil_scoped_release release;
    openfocus::of_float_to_display_u8_cpp(sv, dv, num_threads);
}

void of_bgr_to_rgb_py(
    ConstAnyCpuArray src, AnyCpuArray dst, int num_threads
) {
    const auto sv = make_array_view(src);
    const auto dv = make_array_view(dst);
    nb::gil_scoped_release release;
    openfocus::of_bgr_to_rgb_cpp(sv, dv, num_threads);
}

void background_area4_py(
    nb::ndarray<const uint16_t, nb::shape<-1, -1, 3>, nb::c_contig, nb::device::cpu> image,
    nb::ndarray<const bool, nb::ndim<2>, nb::c_contig, nb::device::cpu> mask,
    nb::ndarray<const float, nb::shape<3>, nb::c_contig, nb::device::cpu> gains,
    nb::ndarray<float, nb::shape<-1, -1, 3>, nb::c_contig, nb::device::cpu> small,
    nb::ndarray<float, nb::ndim<2>, nb::c_contig, nb::device::cpu> coverage,
    int threads
) {
    const size_t height = image.shape(0), width = image.shape(1);
    if (height < 16 || width < 16 || small.shape(0) != height / 4 || small.shape(1) != width / 4
        || mask.is_valid() != coverage.is_valid()
        || (mask.is_valid() && (mask.shape(0) != height || mask.shape(1) != width
                               || coverage.shape(0) != height / 4 || coverage.shape(1) != width / 4))) {
        throw std::invalid_argument("Invalid Auto Background area reduction shape");
    }
    nb::gil_scoped_release release;
    openfocus::background_area4(image.data(), mask.is_valid() ? mask.data() : nullptr, gains.data(),
                                height, width, small.data(), coverage.is_valid() ? coverage.data() : nullptr,
                                threads);
}

void background_add_offsets_py(
    nb::ndarray<const float, nb::shape<-1, -1, 3>, nb::c_contig, nb::device::cpu> image,
    nb::ndarray<const float, nb::shape<-1, -1, 3>, nb::c_contig, nb::device::cpu> coarse,
    nb::ndarray<const float, nb::shape<-1, -1, 3>, nb::c_contig, nb::device::cpu> real_offset,
    nb::ndarray<const float, nb::ndim<2>, nb::c_contig, nb::device::cpu> dist,
    nb::ndarray<const float, nb::ndim<2>, nb::c_contig, nb::device::cpu> width_map,
    nb::ndarray<float, nb::shape<-1, -1, 3>, nb::c_contig, nb::device::cpu> out,
    int threads
) {
    const int64_t height = static_cast<int64_t>(image.shape(0));
    const int64_t width = static_cast<int64_t>(image.shape(1));
    if (out.shape(0) != image.shape(0) || out.shape(1) != image.shape(1)
            || dist.shape(0) != image.shape(0) || dist.shape(1) != image.shape(1)
            || width_map.shape(0) != image.shape(0) || width_map.shape(1) != image.shape(1)) {
        throw std::invalid_argument("Invalid Auto Background add_offsets shape");
    }
    nb::gil_scoped_release release;
    openfocus::background_add_offsets(
        image.data(), coarse.data(), real_offset.data(), dist.data(), width_map.data(), out.data(),
        height, width,
        static_cast<int64_t>(coarse.shape(0)), static_cast<int64_t>(coarse.shape(1)),
        static_cast<int64_t>(real_offset.shape(0)), static_cast<int64_t>(real_offset.shape(1)),
        threads);
}

void background_peel_py(
    nb::ndarray<const uint8_t, nb::ndim<2>, nb::c_contig, nb::device::cpu> mask,
    nb::ndarray<const uint8_t, nb::ndim<2>, nb::c_contig, nb::device::cpu> known,
    nb::ndarray<uint8_t, nb::ndim<2>, nb::c_contig, nb::device::cpu> out,
    int depth
) {
    const int64_t height = static_cast<int64_t>(mask.shape(0));
    const int64_t width = static_cast<int64_t>(mask.shape(1));
    if (known.shape(0) != mask.shape(0) || known.shape(1) != mask.shape(1)
            || out.shape(0) != mask.shape(0) || out.shape(1) != mask.shape(1)) {
        throw std::invalid_argument("Invalid Auto Background peel shape");
    }
    nb::gil_scoped_release release;
    openfocus::background_peel(mask.data(), known.data(), out.data(), height, width, depth);
}

void guided_filter_color_py(
    nb::ndarray<const float, nb::shape<-1, -1, 3>, nb::c_contig, nb::device::cpu> I_rgb,
    nb::ndarray<const float, nb::ndim<2>, nb::c_contig, nb::device::cpu> p,
    nb::ndarray<float, nb::ndim<2>, nb::c_contig, nb::device::cpu> out,
    int32_t r, float eps, int32_t num_threads
) {
    const int64_t height = static_cast<int64_t>(I_rgb.shape(0));
    const int64_t width = static_cast<int64_t>(I_rgb.shape(1));
    if (height > std::numeric_limits<int32_t>::max()
            || width > std::numeric_limits<int32_t>::max()) {
        throw std::invalid_argument("Guided filter image is too large");
    }
    if (p.shape(0) != I_rgb.shape(0) || p.shape(1) != I_rgb.shape(1)
            || out.shape(0) != I_rgb.shape(0) || out.shape(1) != I_rgb.shape(1)) {
        throw std::invalid_argument("Invalid guided filter shape");
    }
    nb::gil_scoped_release release;
    openfocus::guided_filter_color_cpp(
        I_rgb.data(), p.data(), out.data(),
        static_cast<int32_t>(height), static_cast<int32_t>(width), r, eps, num_threads);
}

void background_reduce_energy_f32_py(
    nb::ndarray<const float, nb::shape<-1, -1, -1>, nb::c_contig, nb::device::cpu> energy,
    nb::ndarray<float, nb::ndim<2>, nb::c_contig, nb::device::cpu> peak,
    nb::ndarray<float, nb::ndim<2>, nb::c_contig, nb::device::cpu> median,
    AnyCpuArray indices,
    int32_t y_start, int32_t y_stop, int32_t num_threads
) {
    const int64_t frames = static_cast<int64_t>(energy.shape(0));
    const int64_t height = static_cast<int64_t>(energy.shape(1));
    const int64_t width = static_cast<int64_t>(energy.shape(2));
    if (frames < 1 || height < 1 || width < 1) {
        throw std::invalid_argument("Invalid background reduce energy shape");
    }
    if (frames > std::numeric_limits<int32_t>::max()
            || height > std::numeric_limits<int32_t>::max()
            || width > std::numeric_limits<int32_t>::max()) {
        throw std::invalid_argument("Background reduce energy array is too large");
    }
    const bool indices_c_contig = (indices.ndim() == 2
        && static_cast<int64_t>(indices.shape(0)) == height
        && static_cast<int64_t>(indices.shape(1)) == width
        && (width <= 1 || static_cast<int64_t>(indices.stride(1)) == 1)
        && (height <= 1 || static_cast<int64_t>(indices.stride(0)) == width));
    if (peak.shape(0) != height || peak.shape(1) != width
            || median.shape(0) != height || median.shape(1) != width
            || !indices_c_contig) {
        throw std::invalid_argument("Invalid background reduce energy output shape");
    }
    bool indices_u16 = false;
    if (indices.dtype() == nb::dtype<uint16_t>()) {
        indices_u16 = true;
    } else if (indices.dtype() != nb::dtype<uint8_t>()) {
        throw std::invalid_argument("background reduce energy indices must be uint8 or uint16");
    }
    void* indices_ptr = indices.data();
    nb::gil_scoped_release release;
    openfocus::background_reduce_energy_f32_cpp(
        energy.data(), static_cast<int32_t>(frames), static_cast<int32_t>(height),
        static_cast<int32_t>(width), y_start, y_stop, peak.data(), median.data(),
        indices_ptr, indices_u16, num_threads);
}

// --------------------------------------------------------------------------
// Sensor-coordinate defect scan, component split and repair
// --------------------------------------------------------------------------
template <typename T>
nb::ndarray<nb::numpy, T, nb::ndim<1>> numpy_1d(std::vector<T>&& values) {
    const int64_t count = static_cast<int64_t>(values.size());
    T* buffer = new T[count == 0 ? 1 : static_cast<size_t>(count)];
    if (count != 0) {
        std::memcpy(buffer, values.data(), values.size() * sizeof(T));
    }
    nb::capsule owner(buffer, [](void* p) noexcept { delete[] static_cast<T*>(p); });
    return nb::ndarray<nb::numpy, T, nb::ndim<1>>(buffer, {static_cast<size_t>(count)}, owner);
}

nb::ndarray<nb::numpy, uint8_t, nb::ndim<2>> numpy_u8_2d(std::vector<uint8_t>&& values,
                                                        int64_t rows, int64_t cols) {
    uint8_t* buffer = new uint8_t[values.empty() ? 1 : values.size()];
    if (!values.empty()) {
        std::memcpy(buffer, values.data(), values.size());
    }
    nb::capsule owner(buffer, [](void* p) noexcept { delete[] static_cast<uint8_t*>(p); });
    return nb::ndarray<nb::numpy, uint8_t, nb::ndim<2>>(buffer, {static_cast<size_t>(rows), static_cast<size_t>(cols)}, owner);
}

template <typename Arr>
bool packed_strides(const Arr& arr) {
    int64_t expected = 1;
    for (int axis = static_cast<int>(arr.ndim()) - 1; axis >= 0; --axis) {
        const int64_t shape = static_cast<int64_t>(arr.shape(axis));
        if (shape > 1) {
            if (arr.stride(axis) != expected) {
                return false;
            }
            expected *= shape;
        }
    }
    return true;
}

template <typename Arr>
void require_cpu_3d(const Arr& arr, const char* what) {
    if (arr.ndim() != 3) {
        throw std::invalid_argument(std::string(what) + " must be (height, width, channels)");
    }
    if (!packed_strides(arr)) {
        throw std::invalid_argument(std::string(what) + " must be C-contiguous");
    }
}

template <typename Arr>
bool cpu_array_is_u16(const Arr& arr, const char* what) {
    if (arr.dtype() == nb::dtype<uint8_t>()) {
        return false;
    }
    if (arr.dtype() == nb::dtype<uint16_t>()) {
        return true;
    }
    throw std::invalid_argument(std::string(what) + " must be uint8 or uint16");
}

nb::ndarray<nb::numpy, uint8_t, nb::ndim<2>> sensor_scan_tile_py(
    ConstAnyCpuArray tile, int64_t row_start, int64_t row_stop,
    int64_t col_start, int64_t col_stop, int64_t channels,
    int64_t color_channels, bool use_median7, int64_t num_threads) {
    require_cpu_3d(tile, "sensor tile");
    const int64_t th = static_cast<int64_t>(tile.shape(0));
    const int64_t tw = static_cast<int64_t>(tile.shape(1));
    const int64_t pc = static_cast<int64_t>(tile.shape(2));
    if (row_start < 0 || row_stop > th || row_stop <= row_start
            || col_start < 0 || col_stop > tw || col_stop <= col_start) {
        throw std::invalid_argument("sensor tile window is out of bounds");
    }
    if (channels < 1 || channels > pc || channels > 3) {
        throw std::invalid_argument("sensor tile channel count must be 1..min(3, pixel channels)");
    }
    const bool is_u16 = cpu_array_is_u16(tile, "sensor tile");
    std::vector<uint8_t> flags(static_cast<size_t>((row_stop - row_start) * (col_stop - col_start)));
    {
        nb::gil_scoped_release release;
        openfocus::sensor_scan_tile(
            tile.data(), th, tw, row_start, row_stop, col_start, col_stop,
            static_cast<int>(channels), static_cast<int>(pc), static_cast<int>(color_channels),
            is_u16, use_median7, static_cast<int>(num_threads), flags.data());
    }
    return numpy_u8_2d(std::move(flags), row_stop - row_start, col_stop - col_start);
}

nb::ndarray<nb::numpy, uint8_t, nb::ndim<1>> sensor_eval_sites_py(
    ConstAnyCpuArray image,
    nb::ndarray<const int64_t, nb::ro, nb::ndim<1>, nb::c_contig, nb::device::cpu> sites,
    int64_t channels, int64_t color_channels, bool use_median7,
    bool high_byte_diff, int64_t num_threads) {
    require_cpu_3d(image, "sensor image");
    const int64_t h = static_cast<int64_t>(image.shape(0));
    const int64_t w = static_cast<int64_t>(image.shape(1));
    const int64_t pc = static_cast<int64_t>(image.shape(2));
    if (channels < 1 || channels > pc || channels > 3) {
        throw std::invalid_argument("sensor image channel count must be 1..min(3, pixel channels)");
    }
    const bool is_u16 = cpu_array_is_u16(image, "sensor image");
    std::vector<uint8_t> flags(static_cast<size_t>(sites.shape(0)));
    {
        nb::gil_scoped_release release;
        openfocus::sensor_eval_sites(
            image.data(), h, w, sites.data(), static_cast<int64_t>(sites.shape(0)),
            static_cast<int>(channels), static_cast<int>(pc), static_cast<int>(color_channels),
            is_u16, use_median7, high_byte_diff, static_cast<int>(num_threads), flags.data());
    }
    return numpy_1d(std::move(flags));
}

std::tuple<nb::ndarray<nb::numpy, int64_t, nb::ndim<1>>,
           nb::ndarray<nb::numpy, int64_t, nb::ndim<1>>,
           nb::ndarray<nb::numpy, int32_t, nb::ndim<1>>,
           nb::ndarray<nb::numpy, int32_t, nb::ndim<1>>,
           nb::ndarray<nb::numpy, int32_t, nb::ndim<1>>,
           nb::ndarray<nb::numpy, int32_t, nb::ndim<1>>>
sensor_filter_components_py(
    nb::ndarray<const int64_t, nb::ro, nb::ndim<1>, nb::c_contig, nb::device::cpu> sites,
    int64_t height, int64_t width) {
    openfocus::SensorComponents comps;
    {
        nb::gil_scoped_release release;
        comps = openfocus::sensor_filter_components(
            sites.data(), static_cast<int64_t>(sites.shape(0)), height, width);
    }
    return {numpy_1d(std::move(comps.offsets)), numpy_1d(std::move(comps.indices)),
            numpy_1d(std::move(comps.min_r)), numpy_1d(std::move(comps.max_r)),
            numpy_1d(std::move(comps.min_c)), numpy_1d(std::move(comps.max_c))};
}

void sensor_repair_frame_py(
    ConstAnyCpuArray src, AnyCpuArray dst,
    nb::ndarray<const int64_t, nb::ro, nb::ndim<1>, nb::c_contig, nb::device::cpu> isolated,
    nb::ndarray<const int64_t, nb::ro, nb::ndim<1>, nb::c_contig, nb::device::cpu> clusters,
    nb::ndarray<nb::ro, nb::device::cpu> cluster_mask,
    int64_t radius, int64_t num_threads,
    nb::ndarray<nb::ro, nb::device::cpu> isolated_mask) {
    require_cpu_3d(src, "sensor source");
    require_cpu_3d(dst, "sensor output");
    if (src.shape(0) != dst.shape(0) || src.shape(1) != dst.shape(1)
            || src.shape(2) != dst.shape(2)) {
        throw std::invalid_argument("sensor source and output shapes must match");
    }
    const int64_t h = static_cast<int64_t>(src.shape(0));
    const int64_t w = static_cast<int64_t>(src.shape(1));
    const int64_t pc = static_cast<int64_t>(src.shape(2));
    if (pc < 1 || pc > 4) {
        throw std::invalid_argument("sensor source channel count must be between 1 and 4");
    }
    const bool is_u16 = cpu_array_is_u16(src, "sensor source");
    if (cpu_array_is_u16(dst, "sensor output") != is_u16) {
        throw std::invalid_argument("sensor source and output dtypes must match");
    }
    const int channels = (pc == 1 || pc == 2) ? 1 : 3;
    const int64_t* isolated_ptr = isolated.is_valid() ? isolated.data() : nullptr;
    const int64_t isolated_count = isolated.is_valid() ? static_cast<int64_t>(isolated.shape(0)) : 0;
    const int64_t* clusters_ptr = clusters.is_valid() ? clusters.data() : nullptr;
    const int64_t cluster_count = clusters.is_valid() ? static_cast<int64_t>(clusters.shape(0)) : 0;
    const void* cluster_mask_ptr = nullptr;
    bool cluster_mask_u16 = false;
    if (cluster_mask.is_valid()) {
        if (cluster_mask.ndim() != 2 || !packed_strides(cluster_mask)) {
            throw std::invalid_argument("cluster mask must be a C-contiguous 2-D array");
        }
        if (cluster_mask.shape(0) != h || cluster_mask.shape(1) != w) {
            throw std::invalid_argument("cluster mask shape must match sensor source height and width");
        }
        cluster_mask_u16 = cpu_array_is_u16(cluster_mask, "cluster mask");
        cluster_mask_ptr = cluster_mask.data();
    }
    const void* isolated_mask_ptr = nullptr;
    bool isolated_mask_u16 = false;
    if (isolated_mask.is_valid()) {
        if (isolated_mask.ndim() != 2 || !packed_strides(isolated_mask)) {
            throw std::invalid_argument("isolated mask must be a C-contiguous 2-D array");
        }
        if (isolated_mask.shape(0) != h || isolated_mask.shape(1) != w) {
            throw std::invalid_argument("isolated mask shape must match sensor source height and width");
        }
        isolated_mask_u16 = cpu_array_is_u16(isolated_mask, "isolated mask");
        isolated_mask_ptr = isolated_mask.data();
    }
    {
        nb::gil_scoped_release release;
        openfocus::sensor_repair_frame(
            src.data(), dst.data(), h, w, static_cast<int>(pc), channels, is_u16,
            isolated_ptr, isolated_count, clusters_ptr, cluster_count,
            cluster_mask_ptr, cluster_mask_u16, isolated_mask_ptr, isolated_mask_u16,
            static_cast<int>(radius), static_cast<int>(num_threads));
    }
}

std::tuple<nb::ndarray<nb::numpy, int64_t, nb::ndim<1>>,
           nb::ndarray<nb::numpy, int64_t, nb::ndim<1>>>
sensor_verify_candidates_py(
    nb::list frames,
    nb::ndarray<const int64_t, nb::ro, nb::ndim<1>, nb::c_contig, nb::device::cpu> sites,
    int64_t channels, int64_t color_channels, bool use_median7,
    int64_t min_votes, int64_t num_threads) {
    std::vector<openfocus::SensorFrameView> views;
    views.reserve(static_cast<size_t>(frames.size()));
    for (nb::handle item : frames) {
        ConstAnyCpuArray frame = nb::cast<ConstAnyCpuArray>(item);
        if (frame.ndim() < 2 || frame.ndim() > 3) {
            throw std::invalid_argument("sensor frame must be 2-D or 3-D");
        }
        if (!packed_strides(frame)) {
            throw std::invalid_argument("sensor frame must be C-contiguous");
        }
        openfocus::SensorFrameView view;
        view.data = frame.data();
        view.height = static_cast<int64_t>(frame.shape(0));
        view.width = static_cast<int64_t>(frame.shape(1));
        view.pixel_channels = frame.ndim() == 3 ? static_cast<int>(frame.shape(2)) : 1;
        view.is_u16 = cpu_array_is_u16(frame, "sensor frame");
        views.push_back(view);
    }
    openfocus::SensorVerifyResult result;
    {
        nb::gil_scoped_release release;
        result = openfocus::sensor_verify_candidates(
            views, sites.data(), static_cast<int64_t>(sites.shape(0)),
            static_cast<int>(channels), static_cast<int>(color_channels), use_median7,
            static_cast<int>(min_votes), static_cast<int>(num_threads));
    }
    return {numpy_1d(std::move(result.isolated)), numpy_1d(std::move(result.cluster))};
}

void sensor_fill_marks_py(
    ConstAnyCpuArray src,
    AnyCpuArray dst,
    nb::ndarray<const int64_t, nb::ro, nb::ndim<1>, nb::c_contig, nb::device::cpu> sites,
    nb::ndarray<const uint8_t, nb::ro, nb::ndim<2>, nb::c_contig, nb::device::cpu> bad_mask,
    int64_t radius,
    int64_t num_threads) {
    if (src.ndim() < 2 || src.ndim() > 3 || dst.ndim() != src.ndim()) {
        throw std::invalid_argument("sensor fill source and destination must match 2-D or 3-D rank");
    }
    if (!packed_strides(src) || !packed_strides(dst)) {
        throw std::invalid_argument("sensor fill source and destination must be C-contiguous");
    }
    const int64_t h = static_cast<int64_t>(src.shape(0));
    const int64_t w = static_cast<int64_t>(src.shape(1));
    const int64_t pc = src.ndim() == 3 ? static_cast<int64_t>(src.shape(2)) : 1;
    if (static_cast<int64_t>(dst.shape(0)) != h || static_cast<int64_t>(dst.shape(1)) != w ||
        (src.ndim() == 3 && static_cast<int64_t>(dst.shape(2)) != pc)) {
        throw std::invalid_argument("sensor fill source and destination shapes must match");
    }
    if (static_cast<int64_t>(bad_mask.shape(0)) != h || static_cast<int64_t>(bad_mask.shape(1)) != w) {
        throw std::invalid_argument("bad_mask shape must match sensor image height and width");
    }
    const bool is_u16 = cpu_array_is_u16(src, "sensor fill source");
    if (cpu_array_is_u16(dst, "sensor fill destination") != is_u16) {
        throw std::invalid_argument("sensor fill source and destination dtypes must match");
    }
    const int channels = pc == 4 ? 3 : static_cast<int>(pc);
    nb::gil_scoped_release release;
    openfocus::sensor_fill_marks(
        src.data(), dst.data(), h, w, static_cast<int>(pc), channels, is_u16,
        sites.data(), static_cast<int64_t>(sites.shape(0)),
        bad_mask.data(), static_cast<int>(radius), static_cast<int>(num_threads));
}

void of_block_variance_u8_band_py(ConstAnyCpuArray src, int64_t orig_h, int64_t orig_w,
                                  int64_t block_size, AnyCpuArray out_var,
                                  int64_t by_start, int64_t by_stop, bool bgr) {
    const auto sv = make_array_view(src);
    const auto ov = make_array_view(out_var);
    nb::gil_scoped_release release;
    openfocus::misc::block_variance_u8_band(sv, orig_h, orig_w, block_size, ov, by_start, by_stop, bgr);
}

void of_block_variance_f32_py(ConstAnyCpuArray gray, int64_t orig_h, int64_t orig_w,
                              int64_t block_size, AnyCpuArray out_var) {
    const auto gv = make_array_view(gray);
    const auto ov = make_array_view(out_var);
    nb::gil_scoped_release release;
    openfocus::misc::block_variance_f32(gv, orig_h, orig_w, block_size, ov);
}

void of_dct_argmax_update_blocks_py(ConstAnyCpuArray var_map, ConstAnyCpuArray max_var,
                                    AnyCpuArray best_idx, int64_t frame_idx) {
    const auto vv = make_array_view(var_map);
    const auto mv = make_array_view(max_var);
    const auto bv = make_array_view(best_idx);
    nb::gil_scoped_release release;
    openfocus::misc::dct_argmax_update_blocks(vv, mv, bv, frame_idx);
}

void of_dct_median_filter_i32_band_py(ConstAnyCpuArray src, AnyCpuArray dst, int64_t ksize,
                                      int64_t y_start, int64_t y_stop) {
    const auto sv = make_array_view(src);
    const auto dv = make_array_view(dst);
    nb::gil_scoped_release release;
    openfocus::misc::dct_median_filter_i32_band(sv, dv, ksize, y_start, y_stop);
}

void of_median_filter_2d_nearest_py(ConstAnyCpuArray src, AnyCpuArray dst, int64_t ksize,
                                    int num_threads) {
    const auto sv = make_array_view(src);
    const auto dv = make_array_view(dst);
    nb::gil_scoped_release release;
    openfocus::misc::median_filter_2d_nearest(sv, dv, ksize, num_threads);
}

void of_maximum_filter_3x3_reflect_py(ConstAnyCpuArray src, AnyCpuArray dst, int num_threads) {
    const auto sv = make_array_view(src);
    const auto dv = make_array_view(dst);
    nb::gil_scoped_release release;
    openfocus::misc::maximum_filter_3x3_reflect(sv, dv, num_threads);
}

void of_dct_copy_selected_blocks_py(ConstAnyCpuArray src, ConstAnyCpuArray final_idx,
                                    AnyCpuArray dst, int64_t orig_h, int64_t orig_w,
                                    int64_t block_size, int64_t frame_idx, bool is_u16) {
    const auto sv = make_array_view(src);
    const auto iv = make_array_view(final_idx);
    const auto dv = make_array_view(dst);
    nb::gil_scoped_release release;
    openfocus::misc::dct_copy_selected_blocks(sv, iv, dv, orig_h, orig_w, block_size,
                                              frame_idx, is_u16);
}

void of_smf_pack_rgb_window_py(ConstAnyCpuArray src, int64_t y0, int64_t x0, int64_t h, int64_t w,
                               AnyCpuArray dst, double gain, bool is_u16, bool to_f32) {
    const auto sv = make_array_view(src);
    const auto dv = make_array_view(dst);
    nb::gil_scoped_release release;
    openfocus::misc::smf_pack_rgb_window(sv, y0, x0, h, w, dv, gain, is_u16, to_f32);
}

void of_smf_pack_rgb_indexed_py(ConstAnyCpuArray src, ConstAnyCpuArray rows, ConstAnyCpuArray cols,
                                AnyCpuArray dst, double gain, bool is_u16, bool to_f32) {
    const auto sv = make_array_view(src);
    const auto rv = make_array_view(rows);
    const auto cv = make_array_view(cols);
    const auto dv = make_array_view(dst);
    nb::gil_scoped_release release;
    openfocus::misc::smf_pack_rgb_indexed(sv, rv, cv, dv, gain, is_u16, to_f32);
}

void of_smf_rgb_u8_to_luma_window_py(ConstAnyCpuArray src, int64_t y0, int64_t x0, int64_t h, int64_t w,
                                     AnyCpuArray dst) {
    const auto sv = make_array_view(src);
    const auto dv = make_array_view(dst);
    nb::gil_scoped_release release;
    openfocus::misc::smf_rgb_u8_to_luma_window(sv, y0, x0, h, w, dv);
}

void of_smf_rgb_u8_to_luma_indexed_py(ConstAnyCpuArray src, ConstAnyCpuArray rows, ConstAnyCpuArray cols,
                                      AnyCpuArray dst) {
    const auto sv = make_array_view(src);
    const auto rv = make_array_view(rows);
    const auto cv = make_array_view(cols);
    const auto dv = make_array_view(dst);
    nb::gil_scoped_release release;
    openfocus::misc::smf_rgb_u8_to_luma_indexed(sv, rv, cv, dv);
}

void of_smf_u8_to_luma_rows_py(ConstAnyCpuArray src, AnyCpuArray dst,
                               int64_t y_start, int64_t y_stop, bool rgb) {
    const auto sv = make_array_view(src);
    const auto dv = make_array_view(dst);
    nb::gil_scoped_release release;
    openfocus::misc::smf_u8_to_luma_rows(sv, dv, y_start, y_stop, rgb);
}

void of_smf_pack_rows_f32_py(ConstAnyCpuArray src, int64_t y_start, int64_t y_stop,
                             AnyCpuArray dst, bool rgb, bool is_u16) {
    const auto sv = make_array_view(src);
    const auto dv = make_array_view(dst);
    nb::gil_scoped_release release;
    openfocus::misc::smf_pack_rows_f32(sv, y_start, y_stop, dv, rgb, is_u16);
}

void of_v2_weighted_sum_layers_py(ConstAnyCpuArray probs_flat, int64_t p_start, int64_t p_stop,
                                  AnyCpuArray out_flat) {
    const auto pv = make_array_view(probs_flat);
    const auto ov = make_array_view(out_flat);
    nb::gil_scoped_release release;
    openfocus::misc::v2_weighted_sum_layers(pv, p_start, p_stop, ov);
}

void of_v2_scatter_strip_py(ConstAnyCpuArray src, ConstAnyCpuArray idx_strip, int64_t layer,
                            AnyCpuArray out_strip, bool is_rgb, double gain, double clamp_max) {
    const auto sv = make_array_view(src);
    const auto iv = make_array_view(idx_strip);
    const auto ov = make_array_view(out_strip);
    nb::gil_scoped_release release;
    openfocus::misc::v2_scatter_strip(sv, iv, layer, ov, is_rgb, gain, clamp_max);
}

double of_sum_u16_2d_norm_f64_py(ConstAnyCpuArray arr, int64_t start, int64_t stop) {
    const auto av = make_array_view(arr);
    nb::gil_scoped_release release;
    return openfocus::misc::sum_u16_2d_norm_f64(av, start, stop);
}

double of_sum_u16_3ch_norm_f64_py(ConstAnyCpuArray arr, int64_t start, int64_t stop) {
    const auto av = make_array_view(arr);
    nb::gil_scoped_release release;
    return openfocus::misc::sum_u16_3ch_norm_f64(av, start, stop);
}

void of_apply_lut_bgr_rev_rows_py(ConstAnyCpuArray src, ConstAnyCpuArray lut, AnyCpuArray dst,
                                  int64_t start, int64_t stop) {
    const auto sv = make_array_view(src);
    const auto lv = make_array_view(lut);
    const auto dv = make_array_view(dst);
    nb::gil_scoped_release release;
    openfocus::misc::apply_lut_bgr_rev_rows(sv, lv, dv, start, stop);
}

void of_apply_lut_exchange_red_blue_rows_py(AnyCpuArray image, ConstAnyCpuArray lut,
                                            int64_t start, int64_t stop) {
    const auto iv = make_array_view(image);
    const auto lv = make_array_view(lut);
    nb::gil_scoped_release release;
    openfocus::misc::apply_lut_exchange_red_blue_rows(iv, lv, start, stop);
}

void of_apply_lut_bgra_rows_py(ConstAnyCpuArray src, ConstAnyCpuArray lut, AnyCpuArray dst,
                               int64_t start, int64_t stop) {
    const auto sv = make_array_view(src);
    const auto lv = make_array_view(lut);
    const auto dv = make_array_view(dst);
    nb::gil_scoped_release release;
    openfocus::misc::apply_lut_bgra_rows(sv, lv, dv, start, stop);
}

void of_exposure_matched_rows_py(ConstAnyCpuArray src, AnyCpuArray dst,
                                 int64_t start, int64_t stop,
                                 float g0, float g1, float g2) {
    const auto sv = make_array_view(src);
    const auto dv = make_array_view(dst);
    nb::gil_scoped_release release;
    openfocus::misc::exposure_matched_rows(sv, dv, start, stop, g0, g1, g2);
}

void of_u16_bgr_rev_to_display_u8_py(ConstAnyCpuArray src, AnyCpuArray dst,
                                     int64_t start, int64_t stop) {
    const auto sv = make_array_view(src);
    const auto dv = make_array_view(dst);
    nb::gil_scoped_release release;
    openfocus::misc::u16_bgr_rev_to_display_u8(sv, dv, start, stop);
}

void of_convolve_2d_py(ConstAnyCpuArray src, ConstAnyCpuArray kernel, AnyCpuArray dst,
                       int32_t border_mode, int32_t num_threads) {
    const auto sv = make_array_view(src);
    const auto kv = make_array_view(kernel);
    const auto dv = make_array_view(dst);
    if (sv.ndim != 2 || kv.ndim != 2 || dv.ndim != 2) {
        throw std::invalid_argument("of_convolve_2d expects 2-D source, kernel, and destination");
    }
    if (sv.shape[0] != dv.shape[0] || sv.shape[1] != dv.shape[1]
            || sv.itemsize != dv.itemsize || sv.is_float != dv.is_float
            || sv.is_signed != dv.is_signed) {
        throw std::invalid_argument("of_convolve_2d buffers must share one shape and dtype");
    }
    int32_t elem_kind = -1;
    if (!sv.is_float && !sv.is_signed && sv.itemsize == 1) {
        elem_kind = 0;
    } else if (!sv.is_float && !sv.is_signed && sv.itemsize == 2) {
        elem_kind = 1;
    } else if (sv.is_float && sv.itemsize == 4) {
        elem_kind = 2;
    } else if (sv.is_float && sv.itemsize == 8) {
        elem_kind = 3;
    } else {
        throw std::invalid_argument("of_convolve_2d supports uint8, uint16, float32, and float64");
    }
    if (kv.itemsize != 8 || !kv.is_float) {
        throw std::invalid_argument("of_convolve_2d kernel must be float64");
    }
    const bool src_contig = sv.shape[0] == 0 || sv.shape[1] == 0
        || ((sv.shape[1] <= 1 || sv.stride[1] == 1) && (sv.shape[0] <= 1 || sv.stride[0] == sv.shape[1]));
    const bool dst_contig = dv.shape[0] == 0 || dv.shape[1] == 0
        || ((dv.shape[1] <= 1 || dv.stride[1] == 1) && (dv.shape[0] <= 1 || dv.stride[0] == dv.shape[1]));
    const bool kernel_contig = kv.shape[0] == 0 || kv.shape[1] == 0
        || ((kv.shape[1] <= 1 || kv.stride[1] == 1) && (kv.shape[0] <= 1 || kv.stride[0] == kv.shape[1]));
    if (!src_contig || !dst_contig || !kernel_contig) {
        throw std::invalid_argument("of_convolve_2d requires C-contiguous buffers");
    }
    const int32_t rc = [&]() {
        nb::gil_scoped_release release;
        return openfocus::misc::of_convolve_2d_cpp(
            sv.data, dv.data, static_cast<int32_t>(sv.shape[0]), static_cast<int32_t>(sv.shape[1]),
            elem_kind, static_cast<const double*>(kv.data), static_cast<int32_t>(kv.shape[0]),
            static_cast<int32_t>(kv.shape[1]), border_mode, num_threads);
    }();
    if (rc != 0) {
        throw std::invalid_argument("of_convolve_2d rejected its arguments");
    }
}

std::tuple<int32_t, int32_t, double, double, double, double, double, double>
of_sparse_lsqr_f64_py(
        openfocus::ConstI64_1D rows,
        openfocus::ConstI64_1D cols,
        nb::ndarray<const double, nb::ndim<1>, nb::c_contig, nb::device::cpu> data,
        int64_t m,
        int64_t n,
        nb::ndarray<const double, nb::ndim<1>, nb::c_contig, nb::device::cpu> b,
        double damp,
        double atol,
        double btol,
        double conlim,
        int32_t iter_lim,
        nb::ndarray<double, nb::ndim<1>, nb::c_contig, nb::device::cpu> x_out) {
    const int64_t nnz = static_cast<int64_t>(rows.shape(0));
    if (static_cast<int64_t>(cols.shape(0)) != nnz
            || static_cast<int64_t>(data.shape(0)) != nnz) {
        throw std::invalid_argument("sparse LSQR triplets must share one length");
    }
    if (static_cast<int64_t>(b.shape(0)) != m
            || static_cast<int64_t>(x_out.shape(0)) != n) {
        throw std::invalid_argument("sparse LSQR vector shapes must match m and n");
    }
    openfocus::misc::LsqrResult result{};
    {
        nb::gil_scoped_release release;
        result = openfocus::misc::of_sparse_lsqr_f64_cpp(
            rows.data(), cols.data(), data.data(), nnz, m, n, b.data(),
            damp, atol, btol, conlim, iter_lim, x_out.data());
    }
    return {result.istop, result.itn, result.r1norm, result.rnorm,
            result.anorm, result.acond, result.arnorm, result.xnorm};
}

int32_t of_dng_apply_gain_strip_u16_py(
        nb::ndarray<uint16_t, nb::ndim<3>, nb::c_contig, nb::device::cpu> strip_bgr,
        int32_t strip_h,
        int32_t width,
        int32_t channel_index,
        bool is_multiply,
        nb::ndarray<const double, nb::ndim<1>, nb::c_contig, nb::device::cpu> row_axis,
        nb::ndarray<const double, nb::ndim<1>, nb::c_contig, nb::device::cpu> col_axis,
        bool swap_coords,
        nb::ndarray<const float, nb::ndim<1>, nb::c_contig, nb::device::cpu> gains_flat,
        nb::ndarray<const int32_t, nb::ndim<1>, nb::c_contig, nb::device::cpu> gm_offsets,
        nb::ndarray<const int32_t, nb::ndim<1>, nb::c_contig, nb::device::cpu> gm_dims,
        nb::ndarray<const double, nb::ndim<1>, nb::c_contig, nb::device::cpu> gm_params,
        int32_t n_maps,
        int32_t num_threads) {
    if (static_cast<int32_t>(strip_bgr.shape(0)) != strip_h
            || static_cast<int32_t>(strip_bgr.shape(1)) != width
            || static_cast<int32_t>(strip_bgr.shape(2)) != 3) {
        throw std::invalid_argument("strip_bgr shape must be (strip_h, width, 3)");
    }
    if (channel_index < 0 || channel_index > 2) {
        throw std::invalid_argument("channel_index must be in [0, 2]");
    }
    if (static_cast<int32_t>(row_axis.shape(0)) != strip_h
            || static_cast<int32_t>(col_axis.shape(0)) != width) {
        throw std::invalid_argument("axis lengths must match strip_h and width");
    }
    if (n_maps < 0 || static_cast<int32_t>(gm_offsets.shape(0)) < n_maps
            || static_cast<int64_t>(gm_dims.shape(0)) < static_cast<int64_t>(n_maps) * 6
            || static_cast<int64_t>(gm_params.shape(0)) < static_cast<int64_t>(n_maps) * 4) {
        throw std::invalid_argument("gain map metadata arrays are inconsistent");
    }
    int32_t rc = 0;
    {
        nb::gil_scoped_release release;
        rc = openfocus::of_dng_apply_gain_strip_u16_cpp(
            strip_bgr.data(), strip_h, width, channel_index, is_multiply,
            row_axis.data(), col_axis.data(), swap_coords,
            gains_flat.data(), gm_offsets.data(), gm_dims.data(), gm_params.data(),
            n_maps, num_threads);
    }
    return rc;
}

}  // namespace

namespace openfocus {

float of_stack_motion_score_py(
    nb::ndarray<const uint8_t, nb::ndim<3>, nb::c_contig, nb::device::cpu> frames
) {
    const int32_t count = static_cast<int32_t>(frames.shape(0));
    const int32_t height = static_cast<int32_t>(frames.shape(1));
    const int32_t width = static_cast<int32_t>(frames.shape(2));
    nb::gil_scoped_release release;
    return openfocus::misc::stack_motion_score(frames.data(), count, height, width);
}

void of_fixed_marks_judge_u8_py(
    nb::ndarray<const uint8_t, nb::ndim<4>, nb::c_contig, nb::device::cpu> patches,
    nb::ndarray<const float, nb::ndim<2>, nb::c_contig, nb::device::cpu> level_mat,
    nb::ndarray<const uint8_t, nb::ndim<1>, nb::c_contig, nb::device::cpu> ring_mask,
    nb::ndarray<const uint8_t, nb::ndim<1>, nb::c_contig, nb::device::cpu> near_mask,
    int32_t need, double clear_t, double steady_t, double alike_t,
    double alone_t, double far_alone_t, int32_t widest_t,
    nb::ndarray<uint8_t, nb::ndim<1>, nb::c_contig, nb::device::cpu> out_good,
    nb::ndarray<uint8_t, nb::ndim<2>, nb::c_contig, nb::device::cpu> out_cover,
    int32_t num_threads) {
    const int64_t count = static_cast<int64_t>(patches.shape(0));
    const int64_t num_marks = static_cast<int64_t>(patches.shape(1));
    const int64_t num_pixels = static_cast<int64_t>(patches.shape(2));
    const int64_t channels = static_cast<int64_t>(patches.shape(3));
    if (count < 0 || num_marks < 0 || num_pixels <= 0 || channels <= 0) {
        throw std::invalid_argument("of_fixed_marks_judge_u8 has invalid patch shape");
    }
    if (static_cast<int64_t>(level_mat.shape(0)) != num_pixels
            || static_cast<int64_t>(level_mat.shape(1)) <= 0) {
        throw std::invalid_argument("of_fixed_marks_judge_u8 level matrix rows must match pixels");
    }
    if (static_cast<int64_t>(ring_mask.shape(0)) != num_pixels
            || static_cast<int64_t>(near_mask.shape(0)) != num_pixels) {
        throw std::invalid_argument("of_fixed_marks_judge_u8 masks must match pixels");
    }
    if (static_cast<int64_t>(out_good.shape(0)) != num_marks) {
        throw std::invalid_argument("of_fixed_marks_judge_u8 good mask must match marks");
    }
    if (static_cast<int64_t>(out_cover.shape(0)) != num_marks
            || static_cast<int64_t>(out_cover.shape(1)) != num_pixels) {
        throw std::invalid_argument("of_fixed_marks_judge_u8 cover mask must match marks and pixels");
    }
    const int64_t max_i32 = std::numeric_limits<int32_t>::max();
    if (count > max_i32 || num_marks > max_i32
            || num_pixels > max_i32 || channels > max_i32) {
        throw std::invalid_argument("of_fixed_marks_judge_u8 dimensions exceed int32");
    }
    {
        nb::gil_scoped_release release;
        openfocus::fixed_marks_judge_u8(
            patches.data(), static_cast<int32_t>(count), static_cast<int32_t>(num_marks),
            static_cast<int32_t>(num_pixels), static_cast<int32_t>(channels),
            level_mat.data(), ring_mask.data(), near_mask.data(), need,
            static_cast<float>(clear_t), static_cast<float>(steady_t),
            static_cast<float>(alike_t), static_cast<float>(alone_t),
            static_cast<float>(far_alone_t), widest_t,
            out_good.data(), out_cover.data(), num_threads);
    }
}

void register_misc_bindings(nb::module_& m) {
    m.def("background_area4", &background_area4_py, nb::arg("image").noconvert(),
          nb::arg("mask").none().noconvert(), nb::arg("gains").noconvert(),
          nb::arg("small").noconvert(), nb::arg("coverage").none().noconvert(), nb::arg("threads"));
    m.def("background_add_offsets", &background_add_offsets_py, nb::arg("image").noconvert(),
          nb::arg("coarse").noconvert(), nb::arg("real_offset").noconvert(),
          nb::arg("dist").noconvert(), nb::arg("width_map").noconvert(),
          nb::arg("out").noconvert(), nb::arg("threads") = 0);
    m.def("background_peel", &background_peel_py, nb::arg("mask").noconvert(),
          nb::arg("known").noconvert(), nb::arg("out").noconvert(), nb::arg("depth"));
    m.def("guided_filter_color", &guided_filter_color_py, nb::arg("I_rgb").noconvert(),
          nb::arg("p").noconvert(), nb::arg("out").noconvert(), nb::arg("r"),
          nb::arg("eps"), nb::arg("num_threads") = 0);
    m.def("background_reduce_energy_f32", &background_reduce_energy_f32_py,
          nb::arg("energy").noconvert(), nb::arg("peak").noconvert(),
          nb::arg("median").noconvert(), nb::arg("indices").noconvert(),
          nb::arg("y_start") = 0, nb::arg("y_stop") = -1,
          nb::arg("num_threads") = 0);
    m.def("of_table_rows", &of_table_rows_py);
    m.def("of_fill_half_axis", &of_fill_half_axis_py);
    m.def("of_fill_linear_axis", &of_fill_linear_axis_py);
    m.def("of_exposure_mean", &of_exposure_mean_py,
          nb::arg("image"), nb::arg("normalize_uint16"), nb::arg("num_threads") = 4);
    m.def("of_exposure_u16_rgb_sums", &of_exposure_u16_rgb_sums_py, nb::arg("image").noconvert());
    m.def("of_apply_exposure_gain", &of_apply_exposure_gain_py,
          nb::arg("image"), nb::arg("output"), nb::arg("gain"),
          nb::arg("start"), nb::arg("stop"), nb::arg("num_threads") = 1);
    m.def("of_quantize_output", &of_quantize_output_py,
          nb::arg("src"), nb::arg("dst"), nb::arg("is_16bit"), nb::arg("num_threads") = 4);
    m.def("of_tile_accumulate", &of_tile_accumulate_py,
          nb::arg("acc"), nb::arg("weight_acc"), nb::arg("tile"), nb::arg("weight2d"),
          nb::arg("x0"), nb::arg("y0"), nb::arg("num_threads") = 4);
    m.def("of_tile_finalize", &of_tile_finalize_py);
    m.def("of_u16_to_display_u8", &of_u16_to_display_u8_py,
          nb::arg("src"), nb::arg("dst"), nb::arg("bgr_rev") = false, nb::arg("num_threads") = 8);
    m.def("of_float_to_display_u8", &of_float_to_display_u8_py,
          nb::arg("src"), nb::arg("dst"), nb::arg("num_threads") = 8);
    m.def("of_bgr_to_rgb", &of_bgr_to_rgb_py,
          nb::arg("src"), nb::arg("dst"), nb::arg("num_threads") = 8);
    m.def("pack_png_scanlines", &pack_png_scanlines_py,
          nb::arg("src"), nb::arg("dst"), nb::arg("num_threads") = 8);
    m.def("bayer_ahd_linear_u16", &bayer_ahd_linear_u16_py,
          nb::arg("raw"), nb::arg("color"), nb::arg("black"), nb::arg("rgb_cam"),
          nb::arg("cube_root"), nb::arg("flip"), nb::arg("out").noconvert(), nb::arg("num_threads") = 1,
          nb::arg("scale") = nb::none());
    m.def("of_develop_linear_u16", &of_develop_linear_u16_py,
          nb::arg("src"), nb::arg("dst"), nb::arg("scale"), nb::arg("matrix"),
          nb::arg("y_start") = 0, nb::arg("y_stop") = -1,
          nb::arg("src_is_bgr") = true, nb::arg("dst_is_bgr") = true,
          nb::arg("num_threads") = 8);
    m.def("of_lut_swap_bgr_u16", &of_lut_swap_bgr_u16_py,
          nb::arg("src"), nb::arg("dst"), nb::arg("lut"),
          nb::arg("y_start") = 0, nb::arg("y_stop") = -1,
          nb::arg("num_threads") = 4);
    m.def("of_raw_bayer_luma_full_prepare", &of_raw_bayer_luma_full_prepare_py,
          nb::arg("vis"), nb::arg("chroma_half"), nb::arg("g_full"),
          nb::arg("lut_g0"), nb::arg("lut_g1"),
          nb::arg("rr"), nb::arg("rc"), nb::arg("g0r"), nb::arg("g0c"),
          nb::arg("g1r"), nb::arg("g1c"), nb::arg("br"), nb::arg("bc"),
          nb::arg("blk_r"), nb::arg("blk_g0"), nb::arg("blk_g1"), nb::arg("blk_b"),
          nb::arg("white_val"), nb::arg("wb_r"), nb::arg("wb_b"), nb::arg("exp_shift"),
          nb::arg("num_threads") = 0);
    m.def("of_raw_bayer_luma_full_apply", &of_raw_bayer_luma_full_apply_py,
          nb::arg("g_full"), nb::arg("chroma_full"), nb::arg("srgb_lut"), nb::arg("out"),
          nb::arg("num_threads") = 0);
    m.def("sensor_scan_seed_votes_cpp", &sensor_scan_tile_py,
          nb::arg("tile"), nb::arg("row_start"), nb::arg("row_stop"),
          nb::arg("col_start"), nb::arg("col_stop"), nb::arg("channels"),
          nb::arg("color_channels"), nb::arg("use_median7"), nb::arg("num_threads"));
    m.def("sensor_eval_sites_flags_cpp", &sensor_eval_sites_py,
          nb::arg("image"), nb::arg("sites"), nb::arg("channels"), nb::arg("color_channels"),
          nb::arg("use_median7"), nb::arg("high_byte_diff"), nb::arg("num_threads"));
    m.def("sensor_filter_components_cpp", &sensor_filter_components_py,
          nb::arg("sites"), nb::arg("height"), nb::arg("width"));
    m.def("sensor_repair_frame_cpp", &sensor_repair_frame_py,
          nb::arg("src"), nb::arg("dst"), nb::arg("isolated_rc").none(),
          nb::arg("cluster_rc").none(), nb::arg("bad_mask").none(),
          nb::arg("radius"), nb::arg("num_threads"), nb::arg("isolated_mask").none());
    m.def("sensor_verify_candidates_cpp", &sensor_verify_candidates_py,
          nb::arg("frames"), nb::arg("candidate_sites"), nb::arg("channels"),
          nb::arg("color_channels"), nb::arg("use_median7"), nb::arg("min_votes"),
          nb::arg("num_threads"));
    m.def("sensor_fill_marks_cpp", &sensor_fill_marks_py,
          nb::arg("src"), nb::arg("dst"), nb::arg("sites"), nb::arg("bad_mask"),
          nb::arg("radius"), nb::arg("num_threads") = 0);
    m.def("of_block_variance_u8_band", &of_block_variance_u8_band_py);
    m.def("of_block_variance_f32", &of_block_variance_f32_py);
    m.def("of_dct_argmax_update_blocks", &of_dct_argmax_update_blocks_py);
    m.def("of_dct_median_filter_i32_band", &of_dct_median_filter_i32_band_py);
    m.def("of_median_filter_2d_nearest", &of_median_filter_2d_nearest_py,
          nb::arg("src"), nb::arg("dst"), nb::arg("ksize"), nb::arg("num_threads") = 0);
    m.def("of_maximum_filter_3x3_reflect", &of_maximum_filter_3x3_reflect_py,
          nb::arg("src"), nb::arg("dst"), nb::arg("num_threads") = 0);
    m.def("of_convolve_2d", &of_convolve_2d_py,
          nb::arg("src"), nb::arg("kernel"), nb::arg("dst"),
          nb::arg("border_mode"), nb::arg("num_threads") = 0);
    m.def("of_dct_copy_selected_blocks", &of_dct_copy_selected_blocks_py);
    m.def("of_smf_pack_rgb_window", &of_smf_pack_rgb_window_py);
    m.def("of_smf_pack_rgb_indexed", &of_smf_pack_rgb_indexed_py);
    m.def("of_smf_rgb_u8_to_luma_window", &of_smf_rgb_u8_to_luma_window_py);
    m.def("of_smf_rgb_u8_to_luma_indexed", &of_smf_rgb_u8_to_luma_indexed_py);
    m.def("of_smf_u8_to_luma_rows", &of_smf_u8_to_luma_rows_py);
    m.def("of_smf_pack_rows_f32", &of_smf_pack_rows_f32_py);
    m.def("of_v2_weighted_sum_layers", &of_v2_weighted_sum_layers_py);
    m.def("of_v2_scatter_strip", &of_v2_scatter_strip_py);
    m.def("of_sum_u16_2d_norm_f64", &of_sum_u16_2d_norm_f64_py);
    m.def("of_sum_u16_3ch_norm_f64", &of_sum_u16_3ch_norm_f64_py);
    m.def("of_sparse_lsqr_f64", &of_sparse_lsqr_f64_py,
          nb::arg("rows"), nb::arg("cols"), nb::arg("data"),
          nb::arg("m"), nb::arg("n"), nb::arg("b"),
          nb::arg("damp"), nb::arg("atol"), nb::arg("btol"), nb::arg("conlim"),
          nb::arg("iter_lim"), nb::arg("x_out"));
    m.def("of_dng_apply_gain_strip_u16", &of_dng_apply_gain_strip_u16_py,
          nb::arg("strip_bgr"), nb::arg("strip_h"), nb::arg("width"),
          nb::arg("channel_index"), nb::arg("is_multiply"),
          nb::arg("row_axis"), nb::arg("col_axis"), nb::arg("swap_coords"),
          nb::arg("gains_flat"), nb::arg("gm_offsets"), nb::arg("gm_dims"),
          nb::arg("gm_params"), nb::arg("n_maps"), nb::arg("num_threads") = 0);
    m.def("of_apply_lut_bgr_rev_rows", &of_apply_lut_bgr_rev_rows_py);
    m.def("of_apply_lut_exchange_red_blue_rows", &of_apply_lut_exchange_red_blue_rows_py);
    m.def("of_apply_lut_bgra_rows", &of_apply_lut_bgra_rows_py);
    m.def("of_exposure_matched_rows", &of_exposure_matched_rows_py);
    m.def("of_u16_bgr_rev_to_display_u8", &of_u16_bgr_rev_to_display_u8_py);
    m.def("of_stack_motion_score", &of_stack_motion_score_py, nb::arg("frames").noconvert());
    m.def("of_fixed_marks_judge_u8", &of_fixed_marks_judge_u8_py,
          nb::arg("patches"), nb::arg("level_mat"), nb::arg("ring_mask"),
          nb::arg("near_mask"), nb::arg("need"), nb::arg("clear_t"),
          nb::arg("steady_t"), nb::arg("alike_t"), nb::arg("alone_t"),
          nb::arg("far_alone_t"), nb::arg("widest_t"),
          nb::arg("out_good"), nb::arg("out_cover"), nb::arg("num_threads") = 0);
}

}  // namespace openfocus
