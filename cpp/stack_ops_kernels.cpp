#include "stack_ops_kernels.hpp"

#include "thread_pool.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>

namespace openfocus {
namespace {

constexpr int64_t kParallelPixels = 16384;
constexpr int64_t kBandRows = 64;

inline float read_elem(const void* ptr, int32_t kind, int64_t idx) {
    if (kind == 0) return static_cast<float>(static_cast<const uint8_t*>(ptr)[idx]);
    if (kind == 1) return static_cast<float>(static_cast<const uint16_t*>(ptr)[idx]);
    return static_cast<const float*>(ptr)[idx];
}

inline void write_elem(void* ptr, int32_t kind, int64_t idx, float value) {
    if (kind == 0) {
        static_cast<uint8_t*>(ptr)[idx] = static_cast<uint8_t>(value);
    } else if (kind == 1) {
        static_cast<uint16_t*>(ptr)[idx] = static_cast<uint16_t>(value);
    } else {
        static_cast<float*>(ptr)[idx] = value;
    }
}

inline float dtype_domain_max(int32_t kind) {
    return kind == 1 ? 65535.0f : 255.0f;
}

}  // namespace

int32_t of_stack_review_diff(
    const void* a, const void* b, int64_t count,
    int32_t kind_a, int32_t kind_b, double max_diff_tol, double* out_sum) {
    if (count < 0 || kind_a < 0 || kind_a > 1 || kind_b < 0 || kind_b > 1 || !out_sum) return -1;
    if (count > 0 && (!a || !b)) return -1;
    const float scale_a = kind_a == 1 ? 65535.0f : 255.0f;
    const float scale_b = kind_b == 1 ? 65535.0f : 255.0f;
    double sum = 0.0;
    for (int64_t i = 0; i < count; ++i) {
        const float va = read_elem(a, kind_a, i) / scale_a;
        const float vb = read_elem(b, kind_b, i) / scale_b;
        const float diff = std::fabs(va - vb);
        if (static_cast<double>(diff) > max_diff_tol) return 1;
        sum += static_cast<double>(diff);
    }
    *out_sum = sum;
    return 0;
}

int32_t of_exposure_normalize_gain(
    const void* src, void* dst, int32_t height, int32_t width, int32_t channels,
    int32_t src_kind, int32_t dst_kind, float g0, float g1, float g2,
    float pre_scale, float clamp_max, float post_scale, bool round_int, int32_t num_threads) {
    if (height < 0 || width < 0 || (channels != 1 && channels != 3 && channels != 4)) return -1;
    if (src_kind < 0 || src_kind > 2 || dst_kind < 0 || dst_kind > 2) return -1;
    if (height == 0 || width == 0) return 0;
    if (!src || !dst) return -1;

    const float gains[4] = {g0, g1, g2, 1.0f};
    const float int_max = dst_kind == 1 ? 65535.0f : 255.0f;
    const int64_t row_elems = static_cast<int64_t>(width) * channels;
    auto run_rows = [&](int64_t y0, int64_t y1) {
        for (int64_t y = y0; y < y1; ++y) {
            const int64_t row_base = y * row_elems;
            for (int32_t x = 0; x < width; ++x) {
                const int64_t px_base = row_base + static_cast<int64_t>(x) * channels;
                for (int32_t c = 0; c < channels; ++c) {
                    const bool is_alpha = (channels == 4 && c == 3);
                    float v = read_elem(src, src_kind, px_base + c);
                    if (pre_scale != 1.0f) v *= pre_scale;
                    if (!is_alpha) {
                        v *= gains[c];
                        if (clamp_max > 0.0f) v = std::clamp(v, 0.0f, clamp_max);
                    }
                    if (post_scale != 1.0f) v *= post_scale;
                    if (dst_kind != 2) {
                        if (round_int) v = std::nearbyintf(v);
                        v = std::clamp(v, 0.0f, int_max);
                    }
                    write_elem(dst, dst_kind, px_base + c, v);
                }
            }
        }
    };
    if (static_cast<int64_t>(height) * width >= kParallelPixels) {
        parallel_bands(height, kBandRows, num_threads, run_rows);
    } else {
        run_rows(0, height);
    }
    return 0;
}

namespace {

template <typename T>
void normalize_f32_strided_rows(
    const T* src, int64_t stride_row, int64_t stride_col, int64_t stride_ch,
    float* dst, int32_t width, int32_t channels, int32_t row_start, int32_t row_stop,
    float pre_scale, bool apply_scale) {
    const int64_t row_elems = static_cast<int64_t>(width) * channels;
    for (int32_t y = row_start; y < row_stop; ++y) {
        const T* srow = src + static_cast<int64_t>(y) * stride_row;
        float* drow = dst + static_cast<int64_t>(y) * row_elems;
        for (int32_t x = 0; x < width; ++x) {
            const T* sp = srow + static_cast<int64_t>(x) * stride_col;
            float* dp = drow + static_cast<int64_t>(x) * channels;
            for (int32_t c = 0; c < channels; ++c) {
                float value = static_cast<float>(sp[static_cast<int64_t>(c) * stride_ch]);
                if (apply_scale) value *= pre_scale;
                dp[c] = value;
            }
        }
    }
}

}  // namespace

int32_t of_normalize_f32_rows(
    const void* src, int64_t stride_row, int64_t stride_col, int64_t stride_ch,
    void* dst, int32_t height, int32_t width, int32_t channels,
    int32_t src_kind, float pre_scale, int32_t row_start, int32_t row_stop,
    int32_t num_threads) {
    if (height < 0 || width < 0 || channels <= 0 || src_kind < 0 || src_kind > 3) return -1;
    if (row_stop < 0 || row_stop > height) row_stop = height;
    if (row_start < 0 || row_start > row_stop) return -1;
    if (height == 0 || width == 0 || row_start == row_stop) return 0;
    if (!src || !dst) return -1;

    const int64_t row_elems = static_cast<int64_t>(width) * channels;
    const int32_t height_band = row_stop - row_start;
    const bool contiguous = stride_row == row_elems && stride_col == channels
        && (channels == 1 || stride_ch == 1);
    const bool apply_scale = pre_scale != 1.0f;

    if (contiguous && src_kind <= 2 && (channels == 1 || channels == 3 || channels == 4)) {
        const int32_t itemsize = src_kind == 0 ? 1 : (src_kind == 1 ? 2 : 4);
        const int64_t offset = static_cast<int64_t>(row_start) * row_elems;
        const auto* src_band = static_cast<const char*>(src) + offset * itemsize;
        auto* dst_band = static_cast<float*>(dst) + offset;
        return of_exposure_normalize_gain(
            src_band, dst_band, height_band, width, channels, src_kind, 2,
            1.0f, 1.0f, 1.0f, pre_scale, 0.0f, 1.0f, false, num_threads);
    }

    auto* dst_base = static_cast<float*>(dst);
    auto run_rows = [&](int64_t y0, int64_t y1) {
        const int32_t start = row_start + static_cast<int32_t>(y0);
        const int32_t stop = row_start + static_cast<int32_t>(y1);
        if (src_kind == 0) {
            normalize_f32_strided_rows<uint8_t>(
                static_cast<const uint8_t*>(src), stride_row, stride_col, stride_ch,
                dst_base, width, channels, start, stop, pre_scale, apply_scale);
        } else if (src_kind == 1) {
            normalize_f32_strided_rows<uint16_t>(
                static_cast<const uint16_t*>(src), stride_row, stride_col, stride_ch,
                dst_base, width, channels, start, stop, pre_scale, apply_scale);
        } else if (src_kind == 2) {
            normalize_f32_strided_rows<float>(
                static_cast<const float*>(src), stride_row, stride_col, stride_ch,
                dst_base, width, channels, start, stop, pre_scale, apply_scale);
        } else {
            normalize_f32_strided_rows<double>(
                static_cast<const double*>(src), stride_row, stride_col, stride_ch,
                dst_base, width, channels, start, stop, pre_scale, apply_scale);
        }
    };
    if (static_cast<int64_t>(height_band) * width >= kParallelPixels) {
        parallel_bands(height_band, kBandRows, num_threads, run_rows);
    } else {
        run_rows(0, height_band);
    }
    return 0;
}

int32_t of_retouch_apply_dab_gain(
    void* target, int64_t dst_row_stride_elems, const void* src, int64_t src_row_stride_elems,
    const float* blend, int64_t blend_stride, int32_t height, int32_t width,
    int32_t dst_ch, int32_t src_ch, int32_t dst_kind, int32_t src_kind,
    float src_scale, float gain, int32_t num_threads) {
    if (height < 0 || width < 0 || (dst_ch != 1 && dst_ch != 3) || (src_ch != 1 && src_ch != 3)) return -1;
    if (dst_ch == 1 && src_ch == 3) return -1;
    if (dst_kind < 0 || dst_kind > 2 || src_kind < 0 || src_kind > 2) return -1;
    if (dst_row_stride_elems < static_cast<int64_t>(width) * dst_ch) return -1;
    if (src_row_stride_elems < static_cast<int64_t>(width) * src_ch || blend_stride < width) return -1;
    if (height == 0 || width == 0) return 0;
    if (!target || !src || !blend) return -1;

    const float dmax = dtype_domain_max(dst_kind);
    auto run_rows = [&](int64_t y0, int64_t y1) {
        for (int64_t y = y0; y < y1; ++y) {
            const float* brow = blend + y * blend_stride;
            const int64_t dst_row = y * dst_row_stride_elems;
            const int64_t src_row = y * src_row_stride_elems;
            for (int32_t x = 0; x < width; ++x) {
                const float b = brow[x];
                if (b <= 0.0f) continue;
                const int64_t dpx = dst_row + static_cast<int64_t>(x) * dst_ch;
                const int64_t spx = src_row + static_cast<int64_t>(x) * src_ch;
                for (int32_t c = 0; c < dst_ch; ++c) {
                    float sf = read_elem(src, src_kind, spx + (src_ch == 1 ? 0 : c));
                    if (src_scale != 1.0f) sf *= src_scale;
                    if (gain != 1.0f) {
                        sf = std::clamp(sf * gain, 0.0f, dmax);
                    }
                    const float cur = read_elem(target, dst_kind, dpx + c);
                    float out = cur + (sf - cur) * b;
                    if (dst_kind != 2) {
                        out = std::clamp(std::nearbyintf(out), 0.0f, dmax);
                    }
                    write_elem(target, dst_kind, dpx + c, out);
                }
            }
        }
    };
    if (static_cast<int64_t>(height) * width >= kParallelPixels) {
        parallel_bands(height, kBandRows, num_threads, run_rows);
    } else {
        run_rows(0, height);
    }
    return 0;
}

}  // namespace openfocus
