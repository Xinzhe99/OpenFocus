#include "openfocus_c.hpp"
#include "openfocus_c_internal.hpp"
#include "async_pipeline.hpp"
#include "lanczos_warp.hpp"
#include "simd_dispatch.hpp"
#include "thread_pool.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstring>
#include <functional>
#include <stdexcept>
#include <utility>
#include <vector>

#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC optimize("no-math-errno")
#endif

namespace openfocus {
using namespace pyr_detail;
namespace {

void up_horiz_3c_span(
    const float* sr,
    float* dr,
    int64_t coarse_w,
    int64_t out_w,
    int64_t x_start,
    int64_t x_stop
) {
    const int64_t ix_start = std::min(out_w, int64_t{4});
    const int64_t raw_stop = (coarse_w >= 3) ? std::min(out_w, 2 * (coarse_w - 2)) : ix_start;
    const int64_t pair_stop = ix_start + (std::max(int64_t{0}, raw_stop - ix_start) & ~int64_t{1});

    const int64_t left_end = std::min(x_stop, ix_start);
    for (int64_t x = x_start; x < left_end; ++x) {
        const float* w = (x & 1) ? kOddWeights : kEvenWeights;
        const int64_t left = x / 2 - 2;
        const int64_t first = std::max(int64_t{0}, -left);
        const int64_t last = std::min(int64_t{5}, coarse_w - left);
        float total = 0.0f;
        for (int64_t k = first; k < last; ++k) total += w[k];
        for (int64_t c = 0; c < 3; ++c) {
            float val = 0.0f;
            for (int64_t k = first; k < last; ++k) {
                val += sr[(left + k) * 3 + c] * w[k];
            }
            dr[x * 3 + c] = val / total;
        }
    }

    const int64_t mid_start = std::max(x_start, ix_start);
    const int64_t mid_stop = std::min(x_stop, pair_stop);
    if (mid_stop > mid_start) {
        const int64_t even_start = ix_start + ((mid_start - ix_start) & ~int64_t{1});
        const int64_t even_stop = std::min(pair_stop, ix_start + (((mid_stop - ix_start) + 1) & ~int64_t{1}));
        if (simd::use_simd() && (even_stop - even_start) >= 4) {
            simd::pyr_up_horiz_3c_row_avx2(sr, dr, even_start, even_stop, kE0, kE1, kE2, kE3);
        } else {
            for (int64_t x = even_start; x < even_stop; x += 2) {
                const float* p = sr + (x / 2 - 2) * 3;
                float* d0 = dr + x * 3;
                float* d1 = dr + (x + 1) * 3;
                for (int64_t c = 0; c < 3; ++c) {
                    float ve = (p[c] * kE0 + p[3 + c] * kE1) + p[6 + c] * kE2;
                    d0[c] = (ve + p[9 + c] * kE3) + 0.0f;
                    float vo = (0.0f + p[3 + c] * kE3) + p[6 + c] * kE2;
                    d1[c] = (vo + p[9 + c] * kE1) + p[12 + c] * kE0;
                }
            }
        }
    }

    const int64_t right_start = std::max(x_start, pair_stop);
    for (int64_t x = right_start; x < x_stop; ++x) {
        const float* w = (x & 1) ? kOddWeights : kEvenWeights;
        const int64_t left = x / 2 - 2;
        const int64_t first = std::max(int64_t{0}, -left);
        const int64_t last = std::min(int64_t{5}, coarse_w - left);
        float total = 0.0f;
        for (int64_t k = first; k < last; ++k) total += w[k];
        for (int64_t c = 0; c < 3; ++c) {
            float val = 0.0f;
            for (int64_t k = first; k < last; ++k) {
                val += sr[(left + k) * 3 + c] * w[k];
            }
            dr[x * 3 + c] = val / total;
        }
    }
}

template <bool ScaledRaw>
void synth_scalar_row(
    const float* const* hr_ptrs,
    int64_t first_k,
    int64_t last_k,
    const float* wt,
    const ArrayView& src_view,
    const ArrayView* dst_detail,
    uint16_t* w_row,
    uint16_t* best_row,
    uint16_t* win_row,
    int64_t y,
    int64_t height,
    int64_t width,
    int64_t channels,
    float factor,
    bool write_detail,
    bool unfiltered_merge,
    bool first_frame,
    uint16_t index,
    int noise_floor = 0
) {
    const bool y_border = (height > 2) && (y == 0 || y == height - 1);
    const bool use_soft = (noise_floor > 0 && !first_frame && index > 0);
    const float inv = use_soft ? (1.0f / static_cast<float>(static_cast<uint32_t>(index) + 1u)) : 0.0f;
    float total = 0.0f;
    for (int64_t k = first_k; k < last_k; ++k) {
        total += wt[k];
    }
    for (int64_t x = 0; x < width; ++x) {
        const bool is_border = y_border || (width > 2 && (x == 0 || x == width - 1));
        float vals[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float strength = 0.0f;
        for (int64_t c = 0; c < channels; ++c) {
            float lower = 0.0f;
            for (int64_t k = first_k; k < last_k; ++k) {
                lower += hr_ptrs[k][x * channels + c] * wt[k];
            }
            lower /= total;
            const float sample = ScaledRaw
                ? read_raw_scaled(src_view, y, x, c, factor)
                : read_f32(src_view, y, x, c);
            const float value = sample - lower;
            if (c < 4) vals[c] = value;
            if (write_detail && !unfiltered_merge) {
                write_f32(*dst_detail, y, x, c, value);
            }
            if (c < 3) {
                strength += std::abs(value);
            }
        }
        const uint16_t wval = encode_weight(strength, channels, is_border);
        if (unfiltered_merge) {
            const uint16_t prev = best_row[x];
            const bool soft = use_soft && pyr_soft_tie(wval, prev, noise_floor);
            if (first_frame || soft || wval > prev) {
                if (first_frame || !soft || wval > prev) {
                    best_row[x] = wval;
                    if (win_row != nullptr) {
                        win_row[x] = index;
                    }
                }
                for (int64_t c = 0; c < channels; ++c) {
                    if (soft) {
                        const float cur = read_f32(*dst_detail, y, x, c);
                        write_f32(*dst_detail, y, x, c, cur + (vals[c] - cur) * inv);
                    } else {
                        write_f32(*dst_detail, y, x, c, vals[c]);
                    }
                }
            }
        } else if (w_row != nullptr) {
            w_row[x] = wval;
        }
    }
}

}

void of_pyr_process_level0_raw_cpp(
    const ArrayView& source,
    const ArrayView& coarse0,
    const ArrayView& accumulator0,
    const ArrayView& best0,
    const ArrayView* weight0,
    uint16_t* winner,
    int64_t winner_sy,
    float* scratch_pool,
    int64_t scratch_stride_floats,
    float factor,
    bool first,
    uint16_t index,
    uint32_t q,
    uint32_t t,
    int64_t filter_count,
    int num_threads,
    int noise_floor
) {
    const int64_t height = source.shape[0];
    const int64_t width = source.shape[1];
    const int64_t channels = accumulator0.shape[2];
    const int64_t coarse_h = coarse0.shape[0];
    const int64_t coarse_w = coarse0.shape[1];
    if (height <= 0 || width <= 0) {
        return;
    }

    parallel_down_ring_raw(source, coarse0, scratch_pool, scratch_stride_floats, factor, num_threads);

    const int64_t elems = width * channels;
    const int threads = pyr_threads(height * width, num_threads);
    const int64_t up_band = up_ring_band(height, threads);
    const bool packed3 = (channels == 3 && source.ndim == 3
                          && source.stride[2] == 1 && source.stride[1] == 3
                          && accumulator0.stride[2] == 1 && accumulator0.stride[1] == 3
                          && coarse0.stride[2] == 1 && coarse0.stride[1] == 3
                          && (source.itemsize == 1 || source.itemsize == 2));
    const bool use_avx2_3c = packed3 && simd::use_avx2() && width >= 8;
    const bool raw_u8 = (source.itemsize == 1);
    uint16_t* best_base = static_cast<uint16_t*>(best0.data);
    const int64_t best_sy = best0.stride[0];

    if (q == 0 && (first || weight0 == nullptr)) {
        parallel_bands_indexed(height, up_band, threads, [&](int slot, int64_t start, int64_t stop) {
            RowRingCache ring;
            ring.init(scratch_pool + static_cast<int64_t>(slot) * scratch_stride_floats, elems, 5);
            auto compute_u = [&](int64_t cy, float* dst_row) {
                const ArrayView one = make_one_row_f32_view(dst_row, width, channels);
                up_horizontal_impl(coarse0, one, cy, 1);
            };
            for (int64_t y = start; y < stop; ++y) {
                const int64_t top = y / 2 - 2;
                const int odd = static_cast<int>(y & 1);
                const int64_t first_k = std::max(int64_t{0}, -top);
                const int64_t last_k = std::min(int64_t{5}, coarse_h - top);
                const bool y_border = (height > 2) && (y == 0 || y == height - 1);
                uint16_t* br = best_base + y * best_sy;
                uint16_t* win_r = (winner != nullptr) ? (winner + y * winner_sy) : nullptr;

                if (first_k == 0 && last_k == 5 && use_avx2_3c && (first || noise_floor <= 0 || index == 0)) {
                    if (!first && y_border) {
                        continue;
                    }
                    const float* hr0 = odd ? ring.base : ring.get(top, compute_u);
                    const float* hr1 = ring.get(top + 1, compute_u);
                    const float* hr2 = ring.get(top + 2, compute_u);
                    const float* hr3 = ring.get(top + 3, compute_u);
                    const float* hr4 = odd ? ring.get(top + 4, compute_u) : ring.base;
                    const void* raw_r = raw_u8
                        ? static_cast<const void*>(static_cast<const uint8_t*>(source.data) + y * source.stride[0])
                        : static_cast<const void*>(static_cast<const uint16_t*>(source.data) + y * source.stride[0]);
                    float* acc_r = static_cast<float*>(accumulator0.data) + y * accumulator0.stride[0];
                    simd::pyr_level0_unfiltered_merge_3c_from_raw_avx2(
                        hr0, hr1, hr2, hr3, hr4, raw_r, raw_u8, acc_r, br, win_r,
                        width, factor, index, first,
                        odd ? 0.0f : kE0, odd ? kE3 : kE1, kE2, odd ? kE1 : kE3, odd ? kE0 : 0.0f,
                        kPointOne, kWScale, y_border);
                } else {
                    const float* hr_ptrs[5] = {};
                    for (int64_t k = first_k; k < last_k; ++k) {
                        hr_ptrs[k] = ring.get(top + k, compute_u);
                    }
                    synth_scalar_row<true>(
                        hr_ptrs, first_k, last_k, odd ? kOddWeights : kEvenWeights,
                        source, &accumulator0, nullptr, br, win_r,
                        y, height, width, channels, factor, true, true, first, index, noise_floor);
                }
            }
        });
        return;
    }

    if (first) {
        parallel_bands_indexed(height, up_band, threads, [&](int slot, int64_t start, int64_t stop) {
            RowRingCache ring;
            ring.init(scratch_pool + static_cast<int64_t>(slot) * scratch_stride_floats, elems, 5);
            auto compute_u = [&](int64_t cy, float* dst_row) {
                const ArrayView one = make_one_row_f32_view(dst_row, width, channels);
                up_horizontal_impl(coarse0, one, cy, 1);
            };
            for (int64_t y = start; y < stop; ++y) {
                if (winner != nullptr) {
                    std::fill_n(winner + y * winner_sy, width, index);
                }
                const int64_t top = y / 2 - 2;
                const int odd = static_cast<int>(y & 1);
                const int64_t first_k = std::max(int64_t{0}, -top);
                const int64_t last_k = std::min(int64_t{5}, coarse_h - top);
                const bool y_border = (height > 2) && (y == 0 || y == height - 1);

                if (!odd && y + 1 < stop && !y_border
                        && !(height > 2 && y + 1 == height - 1)
                        && first_k == 0 && last_k == 5 && use_avx2_3c) {
                    if (winner != nullptr) {
                        std::fill_n(winner + (y + 1) * winner_sy, width, index);
                    }
                    const float* hr0 = ring.get(top, compute_u);
                    const float* hr1 = ring.get(top + 1, compute_u);
                    const float* hr2 = ring.get(top + 2, compute_u);
                    const float* hr3 = ring.get(top + 3, compute_u);
                    const float* hr4 = ring.get(top + 4, compute_u);
                    const void* raw_e = raw_u8
                        ? static_cast<const void*>(static_cast<const uint8_t*>(source.data) + y * source.stride[0])
                        : static_cast<const void*>(static_cast<const uint16_t*>(source.data) + y * source.stride[0]);
                    const void* raw_o = raw_u8
                        ? static_cast<const void*>(static_cast<const uint8_t*>(source.data) + (y + 1) * source.stride[0])
                        : static_cast<const void*>(static_cast<const uint16_t*>(source.data) + (y + 1) * source.stride[0]);
                    float* acc_e = static_cast<float*>(accumulator0.data) + y * accumulator0.stride[0];
                    float* acc_o = static_cast<float*>(accumulator0.data) + (y + 1) * accumulator0.stride[0];
                    simd::pyr_level0_first_3c_pair_from_raw_avx2(
                        hr0, hr1, hr2, hr3, hr4, raw_e, raw_o, raw_u8,
                        acc_e, acc_o, best_base + y * best_sy, best_base + (y + 1) * best_sy,
                        width, factor, kE0, kE1, kE2, kE3, kPointOne, kWScale);
                    ++y;
                    continue;
                }

                uint16_t* br = best_base + y * best_sy;
                if (first_k == 0 && last_k == 5 && use_avx2_3c) {
                    const float* hr0 = odd ? ring.base : ring.get(top, compute_u);
                    const float* hr1 = ring.get(top + 1, compute_u);
                    const float* hr2 = ring.get(top + 2, compute_u);
                    const float* hr3 = ring.get(top + 3, compute_u);
                    const float* hr4 = odd ? ring.get(top + 4, compute_u) : ring.base;
                    const void* raw_r = raw_u8
                        ? static_cast<const void*>(static_cast<const uint8_t*>(source.data) + y * source.stride[0])
                        : static_cast<const void*>(static_cast<const uint16_t*>(source.data) + y * source.stride[0]);
                    float* acc_r = static_cast<float*>(accumulator0.data) + y * accumulator0.stride[0];
                    simd::pyr_level0_first_3c_from_raw_avx2(
                        hr0, hr1, hr2, hr3, hr4, raw_r, raw_u8, acc_r, br, width, factor,
                        odd ? 0.0f : kE0, odd ? kE3 : kE1, kE2, odd ? kE1 : kE3, odd ? kE0 : 0.0f,
                        kPointOne, kWScale, y_border);
                } else {
                    const float* hr_ptrs[5] = {};
                    for (int64_t k = first_k; k < last_k; ++k) {
                        hr_ptrs[k] = ring.get(top + k, compute_u);
                    }
                    synth_scalar_row<true>(
                        hr_ptrs, first_k, last_k, odd ? kOddWeights : kEvenWeights,
                        source, &accumulator0, br, nullptr, nullptr,
                        y, height, width, channels, factor, true, false, true, index);
                }
            }
            of_depth_axis_iir_cpp(
                best_base + start * best_sy, best_sy, nullptr, 0,
                best_base + start * best_sy, best_sy, stop - start,
                width, q, t, 0, 0, filter_count, 1, 1);
        });
        of_depth_axis_iir_cpp(
            best_base, best_sy, nullptr, 0, best_base, best_sy,
            height, width, q, t, 0, 0, filter_count, 0,
            iir_axis_threads(height * width, 0, num_threads));
        return;
    }

    uint16_t* w_base = static_cast<uint16_t*>(weight0->data);
    const int64_t w_sy = weight0->stride[0];

    parallel_bands_indexed(height, up_band, threads, [&](int slot, int64_t start, int64_t stop) {
        RowRingCache ring;
        ring.init(scratch_pool + static_cast<int64_t>(slot) * scratch_stride_floats, elems, 5);
        auto compute_u = [&](int64_t cy, float* dst_row) {
            const ArrayView one = make_one_row_f32_view(dst_row, width, channels);
            up_horizontal_impl(coarse0, one, cy, 1);
        };
        for (int64_t y = start; y < stop; ++y) {
            const bool y_border = (height > 2) && (y == 0 || y == height - 1);
            if (y_border) {
                std::memset(w_base + y * w_sy, 0, static_cast<size_t>(width) * sizeof(uint16_t));
                continue;
            }
            const int64_t top = y / 2 - 2;
            const int odd = static_cast<int>(y & 1);
            const int64_t first_k = std::max(int64_t{0}, -top);
            const int64_t last_k = std::min(int64_t{5}, coarse_h - top);

            if (!odd && y + 1 < stop && !(height > 2 && y + 1 == height - 1)
                    && first_k == 0 && last_k == 5 && use_avx2_3c) {
                const float* hr0 = ring.get(top, compute_u);
                const float* hr1 = ring.get(top + 1, compute_u);
                const float* hr2 = ring.get(top + 2, compute_u);
                const float* hr3 = ring.get(top + 3, compute_u);
                const float* hr4 = ring.get(top + 4, compute_u);
                const void* raw_e = raw_u8
                    ? static_cast<const void*>(static_cast<const uint8_t*>(source.data) + y * source.stride[0])
                    : static_cast<const void*>(static_cast<const uint16_t*>(source.data) + y * source.stride[0]);
                const void* raw_o = raw_u8
                    ? static_cast<const void*>(static_cast<const uint8_t*>(source.data) + (y + 1) * source.stride[0])
                    : static_cast<const void*>(static_cast<const uint16_t*>(source.data) + (y + 1) * source.stride[0]);
                simd::pyr_level0_weights_3c_pair_from_raw_avx2(
                    hr0, hr1, hr2, hr3, hr4, raw_e, raw_o, raw_u8,
                    w_base + y * w_sy, w_base + (y + 1) * w_sy,
                    width, factor, kE0, kE1, kE2, kE3, kPointOne, kWScale);
                ++y;
                continue;
            }

            uint16_t* wr = w_base + y * w_sy;
            if (first_k == 0 && last_k == 5 && use_avx2_3c) {
                const float* hr0 = odd ? ring.base : ring.get(top, compute_u);
                const float* hr1 = ring.get(top + 1, compute_u);
                const float* hr2 = ring.get(top + 2, compute_u);
                const float* hr3 = ring.get(top + 3, compute_u);
                const float* hr4 = odd ? ring.get(top + 4, compute_u) : ring.base;
                const void* raw_r = raw_u8
                    ? static_cast<const void*>(static_cast<const uint8_t*>(source.data) + y * source.stride[0])
                    : static_cast<const void*>(static_cast<const uint16_t*>(source.data) + y * source.stride[0]);
                simd::pyr_level0_weights_3c_f32_from_raw_avx2(
                    hr0, hr1, hr2, hr3, hr4, raw_r, raw_u8, wr, width, factor,
                    odd ? 0.0f : kE0, odd ? kE3 : kE1, kE2, odd ? kE1 : kE3, odd ? kE0 : 0.0f,
                    kPointOne, kWScale, false);
            } else {
                const float* hr_ptrs[5] = {};
                for (int64_t k = first_k; k < last_k; ++k) {
                    hr_ptrs[k] = ring.get(top + k, compute_u);
                }
                synth_scalar_row<true>(
                    hr_ptrs, first_k, last_k, odd ? kOddWeights : kEvenWeights,
                    source, nullptr, wr, nullptr, nullptr,
                    y, height, width, channels, factor, false, false, false, index);
            }
        }
        if (q > 0) {
            of_depth_axis_iir_cpp(
                w_base + start * w_sy, w_sy, nullptr, 0,
                w_base + start * w_sy, w_sy, stop - start,
                width, q, t, 0, 0, filter_count, 1, 1);
        }
    });

    if (q > 0) {
        of_depth_axis_iir_cpp(
            w_base, w_sy, nullptr, 0, w_base, w_sy,
            height, width, q, t, 0, 0, filter_count, 0,
            iir_axis_threads(height * width, 0, num_threads));
    }

    const bool use_soft = (noise_floor > 0 && index > 0);
    const float inv = use_soft ? (1.0f / static_cast<float>(static_cast<uint32_t>(index) + 1u)) : 0.0f;
    const bool simd_skip = !use_soft && simd::use_simd() && width >= 16;
    const int64_t num_blks = (width + 63) / 64;

    parallel_bands_indexed(height, kRingUpBand, threads, [&](int slot, int64_t band_start, int64_t band_stop) {
        float* worker_buf = scratch_pool + static_cast<int64_t>(slot) * scratch_stride_floats;

        if (!use_soft && use_avx2_3c && num_blks <= 256) {
            for (int64_t s0 = band_start; s0 < band_stop; s0 += 16) {
                const int64_t s1 = std::min(band_stop, s0 + 16);
                const int n_rows = static_cast<int>(s1 - s0);
                uint16_t row_active_bits = 0;
                uint64_t band_blks[4] = {0, 0, 0, 0};
                uint64_t row_blks[16][4] = {};

                for (int r = 0; r < n_rows; ++r) {
                    const int64_t y = s0 + r;
                    const uint16_t* wr = w_base + y * w_sy;
                    const uint16_t* br = best_base + y * best_sy;
                    bool any_r = false;
                    for (int64_t blk = 0; blk < num_blks; ++blk) {
                        const int64_t bx = blk * 64;
                        const int64_t bw = std::min<int64_t>(64, width - bx);
                        bool blk_gt = false;
                        if (bw >= 16) {
                            blk_gt = simd::pyr_any_gt_u16_avx2(wr + bx, br + bx, bw);
                        } else {
                            for (int64_t k = 0; k < bw; ++k) {
                                if (wr[bx + k] > br[bx + k]) {
                                    blk_gt = true;
                                    break;
                                }
                            }
                        }
                        if (blk_gt) {
                            any_r = true;
                            const uint64_t bit = uint64_t{1} << (blk & 63);
                            band_blks[blk >> 6] |= bit;
                            row_blks[r][blk >> 6] |= bit;
                        }
                    }
                    if (any_r) {
                        row_active_bits |= static_cast<uint16_t>(1u << r);
                    }
                }
                if (row_active_bits == 0) {
                    continue;
                }

                RowRingCache ring;
                ring.init(worker_buf, elems, 5);
                auto compute_u_spans = [&](int64_t cy, float* dst_row) {
                    const float* sr = static_cast<const float*>(coarse0.data) + cy * coarse0.stride[0];
                    int64_t blk = 0;
                    while (blk < num_blks) {
                        if (((band_blks[blk >> 6] >> (blk & 63)) & 1u) == 0u) {
                            ++blk;
                            continue;
                        }
                        const int64_t b_start = blk;
                        while (blk < num_blks && ((band_blks[blk >> 6] >> (blk & 63)) & 1u) != 0u) {
                            ++blk;
                        }
                        up_horiz_3c_span(sr, dst_row, coarse_w, width,
                                         b_start * 64, std::min(width, blk * 64));
                    }
                };

                for (int r = 0; r < n_rows; ++r) {
                    if (((row_active_bits >> r) & 1u) == 0u) {
                        continue;
                    }
                    const int64_t y = s0 + r;
                    const int64_t top = y / 2 - 2;
                    const int odd = static_cast<int>(y & 1);
                    const int64_t first_k = std::max(int64_t{0}, -top);
                    const int64_t last_k = std::min(int64_t{5}, coarse_h - top);
                    const uint16_t* wr = w_base + y * w_sy;
                    uint16_t* br = best_base + y * best_sy;
                    uint16_t* win_r = (winner != nullptr) ? (winner + y * winner_sy) : nullptr;

                    if (first_k == 0 && last_k == 5) {
                        const float* hr0 = odd ? ring.base : ring.get(top, compute_u_spans);
                        const float* hr1 = ring.get(top + 1, compute_u_spans);
                        const float* hr2 = ring.get(top + 2, compute_u_spans);
                        const float* hr3 = ring.get(top + 3, compute_u_spans);
                        const float* hr4 = odd ? ring.get(top + 4, compute_u_spans) : ring.base;
                        const void* raw_r = raw_u8
                            ? static_cast<const void*>(static_cast<const uint8_t*>(source.data) + y * source.stride[0])
                            : static_cast<const void*>(static_cast<const uint16_t*>(source.data) + y * source.stride[0]);
                        float* acc_r = static_cast<float*>(accumulator0.data) + y * accumulator0.stride[0];
                        const float w0 = odd ? 0.0f : kE0;
                        const float w1 = odd ? kE3 : kE1;
                        const float w2 = kE2;
                        const float w3 = odd ? kE1 : kE3;
                        const float w4 = odd ? kE0 : 0.0f;

                        int64_t blk = 0;
                        while (blk < num_blks) {
                            if (((row_blks[r][blk >> 6] >> (blk & 63)) & 1u) == 0u) {
                                ++blk;
                                continue;
                            }
                            const int64_t b_start = blk;
                            while (blk < num_blks && ((row_blks[r][blk >> 6] >> (blk & 63)) & 1u) != 0u) {
                                ++blk;
                            }
                            simd::pyr_level0_merge_3c_span_avx2(
                                wr, br, win_r, hr0, hr1, hr2, hr3, hr4, raw_r, raw_u8, acc_r,
                                b_start * 64, std::min(width, blk * 64),
                                factor, index, false, w0, w1, w2, w3, w4, kPointOne);
                        }
                    } else {
                        const float* wt = odd ? kOddWeights : kEvenWeights;
                        const float* hr_ptrs[5] = {};
                        for (int64_t k = first_k; k < last_k; ++k) {
                            hr_ptrs[k] = ring.get(top + k, compute_u_spans);
                        }
                        float total = 0.0f;
                        for (int64_t k = first_k; k < last_k; ++k) total += wt[k];
                        for (int64_t x = 0; x < width; ++x) {
                            const uint16_t wval = wr[x];
                            if (wval <= br[x]) continue;
                            br[x] = wval;
                            if (win_r != nullptr) win_r[x] = index;
                            for (int64_t c = 0; c < 3; ++c) {
                                float lower = 0.0f;
                                for (int64_t k = first_k; k < last_k; ++k) {
                                    lower += hr_ptrs[k][x * 3 + c] * wt[k];
                                }
                                lower /= total;
                                const float sample = read_raw_scaled(source, y, x, c, factor);
                                write_f32(accumulator0, y, x, c, sample - lower);
                            }
                        }
                    }
                }
            }
            return;
        }

        RowRingCache ring;
        ring.init(worker_buf, elems, 5);
        auto compute_u = [&](int64_t cy, float* dst_row) {
            const ArrayView one = make_one_row_f32_view(dst_row, width, channels);
            up_horizontal_impl(coarse0, one, cy, 1);
        };
        for (int64_t y = band_start; y < band_stop; ++y) {
            const uint16_t* wr = w_base + y * w_sy;
            uint16_t* br = best_base + y * best_sy;
            bool row_active = false;
            if (simd_skip) {
                row_active = simd::pyr_any_gt_u16_avx2(wr, br, width);
            } else {
                for (int64_t x = 0; x < width; ++x) {
                    if (wr[x] > br[x] || (use_soft && pyr_soft_tie(wr[x], br[x], noise_floor))) {
                        row_active = true;
                        break;
                    }
                }
            }
            if (!row_active) {
                continue;
            }
            const int64_t top = y / 2 - 2;
            const int odd = static_cast<int>(y & 1);
            const float* wt = odd ? kOddWeights : kEvenWeights;
            const int64_t first_k = std::max(int64_t{0}, -top);
            const int64_t last_k = std::min(int64_t{5}, coarse_h - top);
            uint16_t* win_r = (winner != nullptr) ? (winner + y * winner_sy) : nullptr;
            const float* hr_ptrs[5] = {};
            for (int64_t k = first_k; k < last_k; ++k) {
                hr_ptrs[k] = ring.get(top + k, compute_u);
            }
            float total = 0.0f;
            for (int64_t k = first_k; k < last_k; ++k) total += wt[k];
            for (int64_t x = 0; x < width; ++x) {
                const uint16_t wval = wr[x];
                const uint16_t prev = br[x];
                const bool soft = use_soft && pyr_soft_tie(wval, prev, noise_floor);
                if (!soft && wval <= prev) continue;
                if (!soft || wval > prev) {
                    br[x] = wval;
                    if (win_r != nullptr) win_r[x] = index;
                }
                for (int64_t c = 0; c < channels; ++c) {
                    float lower = 0.0f;
                    for (int64_t k = first_k; k < last_k; ++k) {
                        lower += hr_ptrs[k][x * channels + c] * wt[k];
                    }
                    lower /= total;
                    const float sample = read_raw_scaled(source, y, x, c, factor);
                    const float d = sample - lower;
                    if (soft) {
                        const float cur = read_f32(accumulator0, y, x, c);
                        write_f32(accumulator0, y, x, c, cur + (d - cur) * inv);
                    } else {
                        write_f32(accumulator0, y, x, c, d);
                    }
                }
            }
        }
    });
}

void of_pyr_process_level_f32_cpp(
    const ArrayView& fine,
    const ArrayView& coarse,
    const ArrayView& accumulator,
    const ArrayView& best,
    const ArrayView* weight,
    uint16_t* winner,
    int64_t winner_sy,
    float* scratch_pool,
    int64_t scratch_stride_floats,
    bool first,
    uint16_t index,
    uint32_t q,
    uint32_t t,
    int64_t filter_count,
    int num_threads,
    int noise_floor
) {
    const int64_t height = fine.shape[0];
    const int64_t width = fine.shape[1];
    const int64_t channels = fine.shape[2];
    const int64_t coarse_h = coarse.shape[0];
    if (height <= 0 || width <= 0) {
        return;
    }

    parallel_down_ring_f32(fine, coarse, scratch_pool, scratch_stride_floats, num_threads);

    const int64_t elems = width * channels;
    const int threads = pyr_threads(height * width, num_threads);
    const int64_t up_band = up_ring_band(height, threads);
    const bool packed3 = (channels == 3
                          && fine.stride[2] == 1 && fine.stride[1] == 3
                          && accumulator.stride[2] == 1 && accumulator.stride[1] == 3
                          && coarse.stride[2] == 1 && coarse.stride[1] == 3);
    const bool use_avx2_3c = packed3 && simd::use_avx2() && width >= 8;
    uint16_t* best_base = static_cast<uint16_t*>(best.data);
    const int64_t best_sy = best.stride[0];

    if (q == 0 && (first || weight == nullptr)) {
        parallel_bands_indexed(height, up_band, threads, [&](int slot, int64_t start, int64_t stop) {
            RowRingCache ring;
            ring.init(scratch_pool + static_cast<int64_t>(slot) * scratch_stride_floats, elems, 5);
            auto compute_u = [&](int64_t cy, float* dst_row) {
                const ArrayView one = make_one_row_f32_view(dst_row, width, channels);
                up_horizontal_impl(coarse, one, cy, 1);
            };
            for (int64_t y = start; y < stop; ++y) {
                const int64_t top = y / 2 - 2;
                const int odd = static_cast<int>(y & 1);
                const int64_t first_k = std::max(int64_t{0}, -top);
                const int64_t last_k = std::min(int64_t{5}, coarse_h - top);
                const bool y_border = (height > 2) && (y == 0 || y == height - 1);
                uint16_t* br = best_base + y * best_sy;
                uint16_t* win_r = (winner != nullptr) ? (winner + y * winner_sy) : nullptr;

                if (first_k == 0 && last_k == 5 && use_avx2_3c && (first || noise_floor <= 0 || index == 0)) {
                    if (!first && y_border) {
                        continue;
                    }
                    const float* hr0 = odd ? ring.base : ring.get(top, compute_u);
                    const float* hr1 = ring.get(top + 1, compute_u);
                    const float* hr2 = ring.get(top + 2, compute_u);
                    const float* hr3 = ring.get(top + 3, compute_u);
                    const float* hr4 = odd ? ring.get(top + 4, compute_u) : ring.base;
                    const float* fine_r = static_cast<const float*>(fine.data) + y * fine.stride[0];
                    float* acc_r = static_cast<float*>(accumulator.data) + y * accumulator.stride[0];
                    simd::pyr_detail_unfiltered_merge_3c_f32_avx2(
                        hr0, hr1, hr2, hr3, hr4, fine_r, acc_r, br, win_r,
                        width, index, first,
                        odd ? 0.0f : kE0, odd ? kE3 : kE1, kE2, odd ? kE1 : kE3, odd ? kE0 : 0.0f,
                        kPointOne, kWScale, y_border);
                } else {
                    const float* hr_ptrs[5] = {};
                    for (int64_t k = first_k; k < last_k; ++k) {
                        hr_ptrs[k] = ring.get(top + k, compute_u);
                    }
                    synth_scalar_row<false>(
                        hr_ptrs, first_k, last_k, odd ? kOddWeights : kEvenWeights,
                        fine, &accumulator, nullptr, br, win_r,
                        y, height, width, channels, 1.0f, true, true, first, index, noise_floor);
                }
            }
        });
        return;
    }

    if (first) {
        parallel_bands_indexed(height, up_band, threads, [&](int slot, int64_t start, int64_t stop) {
            RowRingCache ring;
            ring.init(scratch_pool + static_cast<int64_t>(slot) * scratch_stride_floats, elems, 5);
            auto compute_u = [&](int64_t cy, float* dst_row) {
                const ArrayView one = make_one_row_f32_view(dst_row, width, channels);
                up_horizontal_impl(coarse, one, cy, 1);
            };
            for (int64_t y = start; y < stop; ++y) {
                if (winner != nullptr) {
                    std::fill_n(winner + y * winner_sy, width, index);
                }
                const int64_t top = y / 2 - 2;
                const int odd = static_cast<int>(y & 1);
                const int64_t first_k = std::max(int64_t{0}, -top);
                const int64_t last_k = std::min(int64_t{5}, coarse_h - top);
                const bool y_border = (height > 2) && (y == 0 || y == height - 1);

                if (!odd && y + 1 < stop && !y_border
                        && !(height > 2 && y + 1 == height - 1)
                        && first_k == 0 && last_k == 5 && use_avx2_3c) {
                    if (winner != nullptr) {
                        std::fill_n(winner + (y + 1) * winner_sy, width, index);
                    }
                    const float* hr0 = ring.get(top, compute_u);
                    const float* hr1 = ring.get(top + 1, compute_u);
                    const float* hr2 = ring.get(top + 2, compute_u);
                    const float* hr3 = ring.get(top + 3, compute_u);
                    const float* hr4 = ring.get(top + 4, compute_u);
                    const float* fe = static_cast<const float*>(fine.data) + y * fine.stride[0];
                    const float* fo = static_cast<const float*>(fine.data) + (y + 1) * fine.stride[0];
                    float* ae = static_cast<float*>(accumulator.data) + y * accumulator.stride[0];
                    float* ao = static_cast<float*>(accumulator.data) + (y + 1) * accumulator.stride[0];
                    simd::pyr_detail_first_3c_pair_f32_avx2(
                        hr0, hr1, hr2, hr3, hr4, fe, fo, ae, ao,
                        best_base + y * best_sy, best_base + (y + 1) * best_sy,
                        width, kE0, kE1, kE2, kE3, kPointOne, kWScale);
                    ++y;
                    continue;
                }

                uint16_t* br = best_base + y * best_sy;
                if (first_k == 0 && last_k == 5 && use_avx2_3c) {
                    const float* hr0 = odd ? ring.base : ring.get(top, compute_u);
                    const float* hr1 = ring.get(top + 1, compute_u);
                    const float* hr2 = ring.get(top + 2, compute_u);
                    const float* hr3 = ring.get(top + 3, compute_u);
                    const float* hr4 = odd ? ring.get(top + 4, compute_u) : ring.base;
                    const float* fr = static_cast<const float*>(fine.data) + y * fine.stride[0];
                    float* ar = static_cast<float*>(accumulator.data) + y * accumulator.stride[0];
                    simd::pyr_detail_first_3c_f32_avx2(
                        hr0, hr1, hr2, hr3, hr4, fr, ar, br, width,
                        odd ? 0.0f : kE0, odd ? kE3 : kE1, kE2, odd ? kE1 : kE3, odd ? kE0 : 0.0f,
                        kPointOne, kWScale, y_border);
                } else {
                    const float* hr_ptrs[5] = {};
                    for (int64_t k = first_k; k < last_k; ++k) {
                        hr_ptrs[k] = ring.get(top + k, compute_u);
                    }
                    synth_scalar_row<false>(
                        hr_ptrs, first_k, last_k, odd ? kOddWeights : kEvenWeights,
                        fine, &accumulator, br, nullptr, nullptr,
                        y, height, width, channels, 1.0f, true, false, true, index);
                }
            }
            of_depth_axis_iir_cpp(
                best_base + start * best_sy, best_sy, nullptr, 0,
                best_base + start * best_sy, best_sy, stop - start,
                width, q, t, 0, 0, filter_count, 1, 1);
        });
        of_depth_axis_iir_cpp(
            best_base, best_sy, nullptr, 0, best_base, best_sy,
            height, width, q, t, 0, 0, filter_count, 0,
            iir_axis_threads(height * width, 0, num_threads));
        return;
    }

    uint16_t* w_base = static_cast<uint16_t*>(weight->data);
    const int64_t w_sy = weight->stride[0];

    parallel_bands_indexed(height, up_band, threads, [&](int slot, int64_t start, int64_t stop) {
        RowRingCache ring;
        ring.init(scratch_pool + static_cast<int64_t>(slot) * scratch_stride_floats, elems, 5);
        auto compute_u = [&](int64_t cy, float* dst_row) {
            const ArrayView one = make_one_row_f32_view(dst_row, width, channels);
            up_horizontal_impl(coarse, one, cy, 1);
        };
        for (int64_t y = start; y < stop; ++y) {
            const int64_t top = y / 2 - 2;
            const int odd = static_cast<int>(y & 1);
            const int64_t first_k = std::max(int64_t{0}, -top);
            const int64_t last_k = std::min(int64_t{5}, coarse_h - top);
            const bool y_border = (height > 2) && (y == 0 || y == height - 1);

            if (!odd && y + 1 < stop && !y_border
                    && !(height > 2 && y + 1 == height - 1)
                    && first_k == 0 && last_k == 5 && use_avx2_3c) {
                const float* hr0 = ring.get(top, compute_u);
                const float* hr1 = ring.get(top + 1, compute_u);
                const float* hr2 = ring.get(top + 2, compute_u);
                const float* hr3 = ring.get(top + 3, compute_u);
                const float* hr4 = ring.get(top + 4, compute_u);
                float* te = static_cast<float*>(fine.data) + y * fine.stride[0];
                float* to = static_cast<float*>(fine.data) + (y + 1) * fine.stride[0];
                simd::pyr_detail_weight_3c_pair_f32_avx2(
                    hr0, hr1, hr2, hr3, hr4, te, to,
                    w_base + y * w_sy, w_base + (y + 1) * w_sy,
                    width, kE0, kE1, kE2, kE3, kPointOne, kWScale);
                ++y;
                continue;
            }

            uint16_t* wr = w_base + y * w_sy;
            if (first_k == 0 && last_k == 5 && use_avx2_3c) {
                const float* hr0 = odd ? ring.base : ring.get(top, compute_u);
                const float* hr1 = ring.get(top + 1, compute_u);
                const float* hr2 = ring.get(top + 2, compute_u);
                const float* hr3 = ring.get(top + 3, compute_u);
                const float* hr4 = odd ? ring.get(top + 4, compute_u) : ring.base;
                float* tr = static_cast<float*>(fine.data) + y * fine.stride[0];
                simd::pyr_detail_weight_3c_f32_avx2(
                    hr0, hr1, hr2, hr3, hr4, tr, wr, width,
                    odd ? 0.0f : kE0, odd ? kE3 : kE1, kE2, odd ? kE1 : kE3, odd ? kE0 : 0.0f,
                    kPointOne, kWScale, y_border);
            } else {
                const float* hr_ptrs[5] = {};
                for (int64_t k = first_k; k < last_k; ++k) {
                    hr_ptrs[k] = ring.get(top + k, compute_u);
                }
                synth_scalar_row<false>(
                    hr_ptrs, first_k, last_k, odd ? kOddWeights : kEvenWeights,
                    fine, &fine, wr, nullptr, nullptr,
                    y, height, width, channels, 1.0f, true, false, false, index);
            }
        }
        if (q > 0) {
            of_depth_axis_iir_cpp(
                w_base + start * w_sy, w_sy, nullptr, 0,
                w_base + start * w_sy, w_sy, stop - start,
                width, q, t, 0, 0, filter_count, 1, 1);
        }
    });

    if (q > 0) {
        of_depth_axis_iir_cpp(
            w_base, w_sy, nullptr, 0, w_base, w_sy,
            height, width, q, t, 0, 0, filter_count, 0,
            iir_axis_threads(height * width, 0, num_threads));
    }

    parallel_bands(height, 64, threads, [&](int64_t start, int64_t stop) {
        of_pyr_merge_f32_cpp(fine, *weight, accumulator, best, winner, winner_sy, false, index, start, stop, noise_floor);
    });
}

void of_pyr_pool_weight_2x2_cpp(
    const ArrayView& src_w,
    const ArrayView& dst_w,
    int num_threads
) {
    const int64_t ph = src_w.shape[0];
    const int64_t pw = src_w.shape[1];
    const int64_t ch = dst_w.shape[0];
    const int64_t cw = dst_w.shape[1];
    if (ph <= 0 || pw <= 0 || ch <= 0 || cw <= 0) {
        return;
    }
    const bool src_is_u16 = (!src_w.is_float && src_w.itemsize == 2);
    const int64_t s_sy = src_w.stride[0];
    const int64_t d_sy = dst_w.stride[0];
    float* dst_base = static_cast<float*>(dst_w.data);
    const int threads = pyr_threads(ch * cw, num_threads);

    parallel_bands(ch, 64, threads, [&](int64_t start, int64_t stop) {
        for (int64_t oy = start; oy < stop; ++oy) {
            const int64_t y0 = std::min(2 * oy, ph - 1);
            const int64_t y1 = std::min(2 * oy + 1, ph - 1);
            float* dr = dst_base + oy * d_sy;
            if (src_is_u16) {
                const uint16_t* r0 = static_cast<const uint16_t*>(src_w.data) + y0 * s_sy;
                const uint16_t* r1 = static_cast<const uint16_t*>(src_w.data) + y1 * s_sy;
                for (int64_t ox = 0; ox < cw; ++ox) {
                    const int64_t x0 = std::min(2 * ox, pw - 1);
                    const int64_t x1 = std::min(2 * ox + 1, pw - 1);
                    const float a = static_cast<float>(r0[x0]);
                    const float b = static_cast<float>(r0[x1]);
                    const float c = static_cast<float>(r1[x0]);
                    const float d = static_cast<float>(r1[x1]);
                    dr[ox] = 0.25f * ((a + b) + (c + d));
                }
            } else {
                const float* r0 = static_cast<const float*>(src_w.data) + y0 * s_sy;
                const float* r1 = static_cast<const float*>(src_w.data) + y1 * s_sy;
                for (int64_t ox = 0; ox < cw; ++ox) {
                    const int64_t x0 = std::min(2 * ox, pw - 1);
                    const int64_t x1 = std::min(2 * ox + 1, pw - 1);
                    dr[ox] = 0.25f * ((r0[x0] + r0[x1]) + (r1[x0] + r1[x1]));
                }
            }
        }
    });
}

void of_pyr_process_guided_level_f32_cpp(
    const ArrayView& fine,
    const ArrayView& coarse,
    const ArrayView& prev_w,
    const ArrayView& cur_w,
    const ArrayView& accumulator,
    const ArrayView& best,
    float* scratch_pool,
    int64_t scratch_stride_floats,
    bool first,
    int num_threads
) {
    const int64_t height = fine.shape[0];
    const int64_t width = fine.shape[1];
    const int64_t channels = fine.shape[2];
    const int64_t coarse_h = coarse.shape[0];
    if (height <= 0 || width <= 0) {
        return;
    }

    of_pyr_pool_weight_2x2_cpp(prev_w, cur_w, num_threads);
    parallel_down_ring_f32(fine, coarse, scratch_pool, scratch_stride_floats, num_threads);

    const int64_t elems = width * channels;
    const int threads = pyr_threads(height * width, num_threads);
    const int64_t up_band = up_ring_band(height, threads);
    const float* w_base = static_cast<const float*>(cur_w.data);
    const int64_t w_sy = cur_w.stride[0];
    float* b_base = static_cast<float*>(best.data);
    const int64_t b_sy = best.stride[0];
    const bool packed = (fine.stride[2] == 1 && fine.stride[1] == channels
                         && accumulator.stride[2] == 1 && accumulator.stride[1] == channels);

    parallel_bands_indexed(height, up_band, threads, [&](int slot, int64_t start, int64_t stop) {
        RowRingCache ring;
        ring.init(scratch_pool + static_cast<int64_t>(slot) * scratch_stride_floats, elems, 5);
        auto compute_u = [&](int64_t cy, float* dst_row) {
            const ArrayView one = make_one_row_f32_view(dst_row, width, channels);
            up_horizontal_impl(coarse, one, cy, 1);
        };
        for (int64_t y = start; y < stop; ++y) {
            const float* wr = w_base + y * w_sy;
            float* br = b_base + y * b_sy;
            if (!first) {
                bool any_win = false;
                for (int64_t x = 0; x < width; ++x) {
                    if (wr[x] > br[x]) {
                        any_win = true;
                        break;
                    }
                }
                if (!any_win) {
                    continue;
                }
            }
            const int64_t top = y / 2 - 2;
            const int odd = static_cast<int>(y & 1);
            const float* wt = odd ? kOddWeights : kEvenWeights;
            const int64_t first_k = std::max(int64_t{0}, -top);
            const int64_t last_k = std::min(int64_t{5}, coarse_h - top);
            const bool interior = (first_k == 0 && last_k == 5);
            const float* hr_ptrs[5] = {};
            if (interior) {
                hr_ptrs[0] = odd ? ring.base : ring.get(top, compute_u);
                hr_ptrs[1] = ring.get(top + 1, compute_u);
                hr_ptrs[2] = ring.get(top + 2, compute_u);
                hr_ptrs[3] = ring.get(top + 3, compute_u);
                hr_ptrs[4] = odd ? ring.get(top + 4, compute_u) : ring.base;
            } else {
                for (int64_t k = first_k; k < last_k; ++k) {
                    hr_ptrs[k] = ring.get(top + k, compute_u);
                }
            }
            float total = 1.0f;
            if (!interior) {
                total = 0.0f;
                for (int64_t k = first_k; k < last_k; ++k) total += wt[k];
            }
            const float w0 = odd ? 0.0f : kE0;
            const float w1 = odd ? kE3 : kE1;
            const float w2 = kE2;
            const float w3 = odd ? kE1 : kE3;
            const float w4 = odd ? kE0 : 0.0f;
            const float* fr = packed ? (static_cast<const float*>(fine.data) + y * fine.stride[0]) : nullptr;
            float* ar = packed ? (static_cast<float*>(accumulator.data) + y * accumulator.stride[0]) : nullptr;

            for (int64_t x = 0; x < width; ++x) {
                const float wval = wr[x];
                if (!first && wval <= br[x]) {
                    continue;
                }
                br[x] = wval;
                const int64_t base_i = x * channels;
                for (int64_t c = 0; c < channels; ++c) {
                    const int64_t i = base_i + c;
                    float lo = 0.0f;
                    if (interior) {
                        lo = (w4 == 0.0f)
                            ? (((hr_ptrs[0][i] * w0 + hr_ptrs[1][i] * w1) + hr_ptrs[2][i] * w2) + hr_ptrs[3][i] * w3)
                            : ((((hr_ptrs[1][i] * w1) + hr_ptrs[2][i] * w2) + hr_ptrs[3][i] * w3) + hr_ptrs[4][i] * w4);
                    } else {
                        for (int64_t k = first_k; k < last_k; ++k) {
                            lo += hr_ptrs[k][i] * wt[k];
                        }
                        lo /= total;
                    }
                    if (packed) {
                        ar[i] = fr[i] - lo;
                    } else {
                        write_f32(accumulator, y, x, c, read_f32(fine, y, x, c) - lo);
                    }
                }
            }
        }
    });
}

namespace {

ArrayView make_f32_3d_view(void* data, int64_t height, int64_t width, int64_t channels) {
    ArrayView view{};
    view.data = data;
    view.shape[0] = height;
    view.shape[1] = width;
    view.shape[2] = channels;
    view.stride[0] = width * channels;
    view.stride[1] = channels;
    view.stride[2] = 1;
    view.ndim = 3;
    view.itemsize = 4;
    view.is_signed = true;
    view.is_float = true;
    return view;
}

ArrayView make_f32_2d_view(void* data, int64_t height, int64_t width) {
    ArrayView view{};
    view.data = data;
    view.shape[0] = height;
    view.shape[1] = width;
    view.shape[2] = 1;
    view.stride[0] = width;
    view.stride[1] = 1;
    view.stride[2] = 1;
    view.ndim = 2;
    view.itemsize = 4;
    view.is_signed = true;
    view.is_float = true;
    return view;
}

ArrayView make_u16_2d_view(void* data, int64_t height, int64_t width) {
    ArrayView view{};
    view.data = data;
    view.shape[0] = height;
    view.shape[1] = width;
    view.shape[2] = 1;
    view.stride[0] = width;
    view.stride[1] = 1;
    view.stride[2] = 1;
    view.ndim = 2;
    view.itemsize = 2;
    view.is_signed = false;
    view.is_float = false;
    return view;
}

ArrayView make_f32_1d_view(void* data, int64_t count) {
    ArrayView view{};
    view.data = data;
    view.shape[0] = count;
    view.stride[0] = 1;
    view.ndim = 1;
    view.itemsize = 4;
    view.is_signed = true;
    view.is_float = true;
    return view;
}

int64_t pyr_iir_weight(float radius) {
    const float r = std::max(radius, 1e-6f);
    const float half = r / 3.0f;
    const float exponent = 1.0f / (half + half);
    const float value = static_cast<float>(
        static_cast<float>(std::pow(0.045999825f, exponent)) * 4096.0f);
    const int64_t quantized = static_cast<int64_t>(value) & ~int64_t{1};
    return std::max(std::max(int64_t{1}, quantized), int64_t{2});
}

std::vector<std::pair<int64_t, int64_t>> pyr_levels(int64_t height, int64_t width) {
    std::vector<std::pair<int64_t, int64_t>> levels;
    levels.emplace_back(height, width);
    for (;;) {
        const int64_t next_h = (height + 1) / 2;
        const int64_t next_w = (width + 1) / 2;
        if (std::min(next_h, next_w) < 8
                && (levels.size() > 1 || (next_h == height && next_w == width))) {
            return levels;
        }
        levels.emplace_back(next_h, next_w);
        height = next_h;
        width = next_w;
    }
}

}  // namespace

void of_pyr_select_coarsest_cpp(
    const ArrayView& coarse,
    const ArrayView& w_prev,
    const ArrayView& coarsest,
    const ArrayView& coarsest_w,
    bool is_first,
    int num_threads
) {
    const int64_t ch = coarsest.shape[0];
    const int64_t cw = coarsest.shape[1];
    const int64_t channels = coarsest.shape[2];
    const int64_t ph = w_prev.shape[0];
    const int64_t pw = w_prev.shape[1];
    if (ch <= 0 || cw <= 0 || ph <= 0 || pw <= 0) {
        return;
    }
    const bool src_u16 = (!w_prev.is_float && w_prev.itemsize == 2);
    const int64_t w_sy = w_prev.stride[0];
    const int64_t w_sx = w_prev.stride[1];
    const int64_t cw_sy = coarsest_w.stride[0];
    const int64_t cw_sx = coarsest_w.stride[1];
    const int64_t c_sy = coarse.stride[0];
    const int64_t c_sx = coarse.stride[1];
    const int64_t c_sc = coarse.stride[2];
    const int64_t o_sy = coarsest.stride[0];
    const int64_t o_sx = coarsest.stride[1];
    const int64_t o_sc = coarsest.stride[2];
    const uint16_t* src_u16_base = static_cast<const uint16_t*>(w_prev.data);
    const float* src_f32_base = static_cast<const float*>(w_prev.data);
    const float* coarse_base = static_cast<const float*>(coarse.data);
    float* coarsest_base = static_cast<float*>(coarsest.data);
    float* weight_base = static_cast<float*>(coarsest_w.data);
    const int threads = pyr_threads(ch * cw, num_threads);

    parallel_bands(ch, 64, threads, [&](int64_t start, int64_t stop) {
        for (int64_t oy = start; oy < stop; ++oy) {
            const int64_t y0 = std::min(2 * oy, ph - 1);
            const int64_t y1 = std::min(2 * oy + 1, ph - 1);
            for (int64_t ox = 0; ox < cw; ++ox) {
                const int64_t x0 = std::min(2 * ox, pw - 1);
                const int64_t x1 = std::min(2 * ox + 1, pw - 1);
                float pooled;
                if (src_u16) {
                    const uint16_t* r0 = src_u16_base + y0 * w_sy;
                    const uint16_t* r1 = src_u16_base + y1 * w_sy;
                    const float a = static_cast<float>(r0[x0 * w_sx]);
                    const float b = static_cast<float>(r0[x1 * w_sx]);
                    const float c = static_cast<float>(r1[x0 * w_sx]);
                    const float d = static_cast<float>(r1[x1 * w_sx]);
                    pooled = 0.25f * ((a + b) + (c + d));
                } else {
                    const float* r0 = src_f32_base + y0 * w_sy;
                    const float* r1 = src_f32_base + y1 * w_sy;
                    pooled = 0.25f * ((r0[x0 * w_sx] + r0[x1 * w_sx])
                                      + (r1[x0 * w_sx] + r1[x1 * w_sx]));
                }
                const int64_t woff = oy * cw_sy + ox * cw_sx;
                if (!is_first && !(pooled > weight_base[woff])) {
                    continue;
                }
                weight_base[woff] = pooled;
                for (int64_t c = 0; c < channels; ++c) {
                    coarsest_base[oy * o_sy + ox * o_sx + c * o_sc] =
                        coarse_base[oy * c_sy + ox * c_sx + c * c_sc];
                }
            }
        }
    });
}

void of_pyr_process_frame_raw_cpp(
    const ArrayView& source,
    const ArrayView& rolling0,
    const ArrayView& rolling1,
    const ArrayView* accumulators,
    const ArrayView* best,
    const ArrayView* guided_w,
    int64_t level_count,
    const ArrayView* weight0,
    const ArrayView& coarsest,
    const ArrayView& coarsest_w,
    uint16_t* winner,
    int64_t winner_sy,
    float* scratch_pool,
    int64_t scratch_stride_floats,
    float factor,
    bool first,
    uint16_t index,
    uint32_t q0,
    uint32_t t0,
    int64_t filter_count,
    int num_threads,
    int noise_floor
) {
    constexpr int64_t kMaxLevels = 64;
    if (level_count <= 0) {
        return;
    }
    if (level_count > kMaxLevels) {
        throw std::invalid_argument("of_pyr_process_frame_raw: too many pyramid levels");
    }
    if (accumulators == nullptr || best == nullptr) {
        throw std::invalid_argument("of_pyr_process_frame_raw: missing level buffers");
    }
    const int64_t channels = accumulators[0].shape[2];
    const int64_t height = source.shape[0];
    const int64_t width = source.shape[1];
    if (height != accumulators[0].shape[0] || width != accumulators[0].shape[1]
            || height <= 0 || width <= 0 || channels <= 0) {
        throw std::invalid_argument("of_pyr_process_frame_raw: source/level shape mismatch");
    }
    if (!first && weight0 == nullptr) {
        throw std::invalid_argument("of_pyr_process_frame_raw: weight0 is required after first frame");
    }
    int64_t level_h[kMaxLevels + 1];
    int64_t level_w[kMaxLevels + 1];
    for (int64_t k = 0; k < level_count; ++k) {
        level_h[k] = accumulators[k].shape[0];
        level_w[k] = accumulators[k].shape[1];
    }
    level_h[level_count] = coarsest.shape[0];
    level_w[level_count] = coarsest.shape[1];
    if (rolling1.data == nullptr
            || rolling1.shape[0] < level_h[1] * level_w[1] * channels) {
        throw std::invalid_argument("of_pyr_process_frame_raw: rolling1 is too small");
    }
    if (level_count >= 2 && (rolling0.data == nullptr
            || rolling0.shape[0] < level_h[2] * level_w[2] * channels)) {
        throw std::invalid_argument("of_pyr_process_frame_raw: rolling0 is too small");
    }
    const int guided_count = (level_count >= 3) ? 2 : (level_count == 2 ? 1 : 0);
    if (guided_count > 0 && guided_w == nullptr) {
        throw std::invalid_argument("of_pyr_process_frame_raw: missing guided weight buffers");
    }

    ArrayView coarse0 = make_f32_3d_view(rolling1.data, level_h[1], level_w[1], channels);
    of_pyr_process_level0_raw_cpp(
        source, coarse0, accumulators[0], best[0], weight0,
        winner, winner_sy, scratch_pool, scratch_stride_floats,
        factor, first, index, q0, t0, filter_count, num_threads, noise_floor);

    ArrayView w_prev = first ? best[0] : *weight0;
    if (level_count == 1) {
        of_pyr_select_coarsest_cpp(
            coarse0, w_prev, coarsest, coarsest_w, first, num_threads);
        return;
    }

    for (int64_t k = 1; k < level_count; ++k) {
        void* fine_data = (k % 2 == 0) ? rolling0.data : rolling1.data;
        void* coarse_data = ((k + 1) % 2 == 0) ? rolling0.data : rolling1.data;
        ArrayView fine = make_f32_3d_view(fine_data, level_h[k], level_w[k], channels);
        ArrayView coarse = make_f32_3d_view(
            coarse_data, level_h[k + 1], level_w[k + 1], channels);
        const int guided_index = guided_count == 1 ? 0 : static_cast<int>((k - 1) % 2);
        if (guided_w[guided_index].data == nullptr
                || guided_w[guided_index].shape[0] < level_h[k] * level_w[k]) {
            throw std::invalid_argument("of_pyr_process_frame_raw: guided weight buffer is too small");
        }
        ArrayView cur_w = make_f32_2d_view(
            guided_w[guided_index].data, level_h[k], level_w[k]);
        of_pyr_process_guided_level_f32_cpp(
            fine, coarse, w_prev, cur_w, accumulators[k], best[k],
            scratch_pool, scratch_stride_floats, first, num_threads);
        w_prev = cur_w;
        if (k == level_count - 1) {
            of_pyr_select_coarsest_cpp(
                coarse, w_prev, coarsest, coarsest_w, first, num_threads);
        }
    }
}

namespace {

template <typename ProduceFn>
OpenFocusCRingSummary fuse_openfocus_c_ring_impl(
    int itemsize,
    size_t num_frames,
    int64_t height,
    int64_t width,
    const double* minv,
    const float* gains,
    const void* wtab,
    uint8_t* output,
    uint16_t* winner,
    int64_t out_h,
    int64_t out_w,
    double smoothing,
    size_t num_slots,
    int producer_workers,
    int fuse_threads,
    bool allow_simd,
    int64_t cancel_at,
    int64_t q0_override,
    int64_t t0_override,
    int64_t fc0_override,
    ProduceFn&& produce_fn,
    const std::function<bool(size_t)>& on_frame = {}
) {
    if (minv == nullptr || gains == nullptr || wtab == nullptr || output == nullptr) {
        throw std::invalid_argument("openfocus_c ring: missing matrix, gain, weight or output data");
    }
    if (itemsize != 1 && itemsize != 2) {
        throw std::invalid_argument("openfocus_c ring: uint8 or uint16 RGB frames required");
    }
    if (num_frames == 0 || num_frames > 65536u) {
        throw std::invalid_argument("openfocus_c ring: between 1 and 65536 frames required");
    }
    if (height <= 0 || width <= 0 || out_h <= 0 || out_w <= 0) {
        throw std::invalid_argument("openfocus_c ring: invalid image geometry");
    }
    const bool is_u8 = (itemsize == 1);
    const int64_t fuse_workers = fuse_threads > 0 ? fuse_threads : 1;
    const size_t frame_bytes = static_cast<size_t>(height) * static_cast<size_t>(width)
        * 3u * static_cast<size_t>(itemsize);
    const size_t slot_bytes = static_cast<size_t>(out_h) * static_cast<size_t>(out_w)
        * 3u * static_cast<size_t>(itemsize);

    int64_t q0 = q0_override;
    int64_t t0 = t0_override;
    int64_t fc0 = fc0_override;
    if (q0 < 0) {
        q0 = 0;
        t0 = 0;
        fc0 = 0;
        const double fuse_smoothing = smoothing * (5.0 / 3.0);
        const float parameter = static_cast<float>(
            std::max(0.0, (fuse_smoothing - 1.0) / 5.0));
        if (parameter > 0.0f) {
            const float extent = static_cast<float>(std::max(out_h, out_w));
            const float radius = static_cast<float>(
                static_cast<float>(extent * parameter) / 100.0f);
            if (radius != 0.0f) {
                q0 = pyr_iir_weight(radius);
                t0 = (4096 - q0) >> 1;
                fc0 = static_cast<int64_t>(radius);
            }
        }
    } else {
        if (t0 < 0) {
            t0 = (4096 - q0) >> 1;
        }
        if (fc0 < 0) {
            fc0 = 0;
        }
    }

    const auto levels = pyr_levels(out_h, out_w);
    const int64_t level_count = static_cast<int64_t>(levels.size()) - 1;
    const float factor = is_u8
        ? static_cast<float>(256.0 / 65280.0)
        : static_cast<float>(1.0 / 65535.0);

    std::vector<std::vector<float>> accumulator_storage;
    std::vector<std::vector<float>> best_f32_storage;
    std::vector<std::vector<float>> guided_storage;
    std::vector<uint16_t> best0;
    std::vector<uint16_t> weight0_storage;
    std::vector<float> rolling0;
    std::vector<float> rolling1;
    std::vector<float> coarsest_storage;
    std::vector<float> coarsest_w_storage;
    std::vector<ArrayView> accumulator_views;
    std::vector<ArrayView> best_views;
    std::vector<ArrayView> guided_views;
    ArrayView rolling0_view{};
    ArrayView rolling1_view{};
    ArrayView weight0_view{};
    ArrayView coarsest_view{};
    ArrayView coarsest_w_view{};
    std::vector<float> scratch;

    if (level_count >= 1) {
        rolling1.resize(static_cast<size_t>(levels[1].first * levels[1].second * 3));
        rolling1_view = make_f32_1d_view(rolling1.data(), static_cast<int64_t>(rolling1.size()));
        if (level_count >= 2) {
            rolling0.resize(static_cast<size_t>(levels[2].first * levels[2].second * 3));
            rolling0_view = make_f32_1d_view(rolling0.data(), static_cast<int64_t>(rolling0.size()));
        }
        accumulator_storage.resize(static_cast<size_t>(level_count));
        accumulator_views.resize(static_cast<size_t>(level_count));
        for (int64_t k = 0; k < level_count; ++k) {
            auto& storage = accumulator_storage[static_cast<size_t>(k)];
            storage.resize(static_cast<size_t>(levels[k].first * levels[k].second * 3));
            accumulator_views[static_cast<size_t>(k)] = make_f32_3d_view(
                storage.data(), levels[k].first, levels[k].second, 3);
        }
        best0.resize(static_cast<size_t>(levels[0].first * levels[0].second));
        best_views.resize(static_cast<size_t>(level_count));
        best_views[0] = make_u16_2d_view(best0.data(), levels[0].first, levels[0].second);
        best_f32_storage.resize(static_cast<size_t>(level_count - 1));
        for (int64_t k = 1; k < level_count; ++k) {
            auto& storage = best_f32_storage[static_cast<size_t>(k - 1)];
            storage.resize(static_cast<size_t>(levels[k].first * levels[k].second));
            best_views[static_cast<size_t>(k)] = make_f32_2d_view(
                storage.data(), levels[k].first, levels[k].second);
        }
        weight0_storage.resize(static_cast<size_t>(levels[0].first * levels[0].second));
        weight0_view = make_u16_2d_view(
            weight0_storage.data(), levels[0].first, levels[0].second);
        if (level_count >= 2) {
            const int guided_count = level_count >= 3 ? 2 : 1;
            guided_storage.resize(static_cast<size_t>(guided_count));
            guided_views.resize(static_cast<size_t>(guided_count));
            for (int i = 0; i < guided_count; ++i) {
                const auto& dims = levels[static_cast<size_t>(1 + i)];
                auto& storage = guided_storage[static_cast<size_t>(i)];
                storage.resize(static_cast<size_t>(dims.first * dims.second));
                guided_views[static_cast<size_t>(i)] = make_f32_1d_view(
                    storage.data(), static_cast<int64_t>(storage.size()));
            }
        }
        coarsest_storage.resize(static_cast<size_t>(levels.back().first * levels.back().second * 3));
        coarsest_view = make_f32_3d_view(
            coarsest_storage.data(), levels.back().first, levels.back().second, 3);
        coarsest_w_storage.resize(static_cast<size_t>(levels.back().first * levels.back().second));
        coarsest_w_view = make_f32_2d_view(
            coarsest_w_storage.data(), levels.back().first, levels.back().second);
    } else {
        coarsest_storage.resize(static_cast<size_t>(out_h * out_w * 3));
        coarsest_view = make_f32_3d_view(coarsest_storage.data(), out_h, out_w, 3);
        if (winner != nullptr) {
            std::fill_n(winner, static_cast<size_t>(out_h * out_w), uint16_t{0});
        }
    }

    const int64_t scratch_floats = std::max<int64_t>(
        16, of_pyr_worker_scratch_floats(out_h, out_w, 3));
    scratch.resize(static_cast<size_t>(std::max<int64_t>(1, fuse_workers))
                   * static_cast<size_t>(scratch_floats));
    const int64_t scratch_stride = scratch_floats;

    FrameRingBuffer ring(num_slots, slot_bytes, num_frames);
    std::atomic<size_t> consumed_atomic{0};
    std::atomic<bool> user_cancelled{false};
    bool order_ok = true;
    bool checksum_ok = true;

    const auto consume_fn = [&](size_t frame, const uint8_t* slot, size_t bytes) {
        if (frame != consumed_atomic.load(std::memory_order_relaxed)) {
            order_ok = false;
        }
        if (slot == nullptr || bytes != slot_bytes) {
            checksum_ok = false;
        }
        ArrayView source{};
        source.data = const_cast<uint8_t*>(slot);
        source.shape[0] = out_h;
        source.shape[1] = out_w;
        source.shape[2] = 3;
        source.stride[0] = out_w * 3;
        source.stride[1] = 3;
        source.stride[2] = 1;
        source.ndim = 3;
        source.itemsize = itemsize;
        source.is_signed = false;
        source.is_float = false;
        if (level_count >= 1) {
            of_pyr_process_frame_raw_cpp(
                source, rolling0_view, rolling1_view,
                accumulator_views.data(), best_views.data(),
                guided_views.empty() ? nullptr : guided_views.data(),
                level_count, &weight0_view, coarsest_view, coarsest_w_view,
                winner, winner != nullptr ? out_w : 0,
                scratch.data(), scratch_stride, factor,
                frame == 0, static_cast<uint16_t>(frame),
                static_cast<uint32_t>(q0), static_cast<uint32_t>(t0), fc0,
                static_cast<int>(fuse_workers), 0);
        } else if (frame == 0) {
            of_pyr_normalize_parallel_cpp(
                source, coarsest_view, factor, static_cast<int>(fuse_workers));
        }
        consumed_atomic.store(frame + 1, std::memory_order_relaxed);
        if (on_frame && on_frame(frame + 1)) {
            user_cancelled.store(true, std::memory_order_relaxed);
        }
    };

    const auto cancel_fn = [&](size_t) {
        return user_cancelled.load(std::memory_order_relaxed)
            || (cancel_at >= 0
                && static_cast<size_t>(cancel_at) < num_frames
                && consumed_atomic.load(std::memory_order_relaxed)
                    >= static_cast<size_t>(cancel_at));
    };

    const bool completed = run_ordered_ring_pipeline_with_worker(
        ring, num_frames, producer_workers, produce_fn, consume_fn, cancel_fn);

    if (completed && !ring.is_cancelled()) {
        ArrayView output_view{};
        output_view.data = output;
        output_view.shape[0] = out_h;
        output_view.shape[1] = out_w;
        output_view.shape[2] = 3;
        output_view.stride[0] = out_w * 3;
        output_view.stride[1] = 3;
        output_view.stride[2] = 1;
        output_view.ndim = 3;
        output_view.itemsize = is_u8 ? 1 : 4;
        output_view.is_signed = !is_u8;
        output_view.is_float = !is_u8;
        if (level_count >= 1) {
            for (int64_t idx = level_count - 1; idx >= 1; --idx) {
                const ArrayView& coarse_view = (idx == level_count - 1)
                    ? coarsest_view
                    : accumulator_views[static_cast<size_t>(idx + 1)];
                of_pyr_reconstruct_level_f32_cpp(
                    coarse_view, accumulator_views[static_cast<size_t>(idx)],
                    scratch.data(), scratch_stride, static_cast<int>(fuse_workers));
            }
            const ArrayView& result_coarse = (level_count == 1)
                ? coarsest_view
                : accumulator_views[1];
            of_pyr_reconstruct_and_output_cpp(
                result_coarse, accumulator_views[0], output_view, is_u8,
                scratch.data(), scratch_stride, static_cast<int>(fuse_workers));
        } else {
            of_pyr_output_parallel_f32_cpp(
                coarsest_view, output_view, is_u8, static_cast<int>(fuse_workers));
        }
    }

    return OpenFocusCRingSummary{
        consumed_atomic.load(std::memory_order_relaxed),
        ring.total_allocated_bytes(),
        order_ok,
        checksum_ok,
        ring.is_cancelled(),
    };
}

}  // namespace

OpenFocusCRingSummary of_fuse_openfocus_c_ring_cpp(
    const uint8_t* frames,
    int itemsize,
    size_t num_frames,
    int64_t height,
    int64_t width,
    const double* minv,
    const float* gains,
    const void* wtab,
    uint8_t* output,
    uint16_t* winner,
    int64_t out_h,
    int64_t out_w,
    double smoothing,
    size_t num_slots,
    int producer_workers,
    int fuse_threads,
    bool allow_simd,
    int64_t cancel_at,
    int64_t q0_override,
    int64_t t0_override,
    int64_t fc0_override
) {
    if (frames == nullptr || minv == nullptr || gains == nullptr
            || wtab == nullptr || output == nullptr) {
        throw std::invalid_argument("openfocus_c ring: missing frame, matrix, gain, weight or output data");
    }
    const size_t frame_bytes = static_cast<size_t>(height) * static_cast<size_t>(width)
        * 3u * static_cast<size_t>(itemsize);
    const auto produce_fn = [&](size_t frame, uint8_t* slot, size_t bytes, int) {
        (void)bytes;
        ArrayView src{};
        src.data = const_cast<uint8_t*>(frames + frame * frame_bytes);
        src.shape[0] = height;
        src.shape[1] = width;
        src.shape[2] = 3;
        src.stride[0] = width * 3;
        src.stride[1] = 3;
        src.stride[2] = 1;
        src.ndim = 3;
        src.itemsize = itemsize;
        src.is_signed = false;
        src.is_float = false;
        ArrayView dst{};
        dst.data = slot;
        dst.shape[0] = out_h;
        dst.shape[1] = out_w;
        dst.shape[2] = 3;
        dst.stride[0] = out_w * 3;
        dst.stride[1] = 3;
        dst.stride[2] = 1;
        dst.ndim = 3;
        dst.itemsize = itemsize;
        dst.is_signed = false;
        dst.is_float = false;
        of_lanczos4_warp_rows_cpp(
            src, dst, minv + frame * 9u, wtab, 0, out_h, allow_simd,
            nullptr, 0, gains + frame * 3u);
    };
    return fuse_openfocus_c_ring_impl(
        itemsize, num_frames, height, width, minv, gains, wtab, output,
        winner, out_h, out_w, smoothing, num_slots, producer_workers,
        fuse_threads, allow_simd, cancel_at, q0_override, t0_override,
        fc0_override, produce_fn);
}

OpenFocusCRingSummary of_fuse_openfocus_c_tiff_ring_cpp(
    const TiffFrameSpec* specs,
    int itemsize,
    size_t num_frames,
    int64_t height,
    int64_t width,
    const double* minv,
    const float* gains,
    const void* wtab,
    uint8_t* output,
    uint16_t* winner,
    int64_t out_h,
    int64_t out_w,
    double smoothing,
    size_t num_slots,
    int producer_workers,
    int fuse_threads,
    bool allow_simd,
    int64_t cancel_at,
    int64_t q0_override,
    int64_t t0_override,
    int64_t fc0_override,
    int warp_threads,
    const std::function<bool(size_t)>& on_frame
) {
    if (specs == nullptr || minv == nullptr || gains == nullptr
            || wtab == nullptr || output == nullptr) {
        throw std::invalid_argument("openfocus_c tiff ring: missing frame spec, matrix, gain, weight or output data");
    }
    if (num_slots == 0) {
        throw std::invalid_argument("openfocus_c tiff ring: num_slots must be positive");
    }
    if (itemsize != 1 && itemsize != 2) {
        throw std::invalid_argument("openfocus_c tiff ring: uint8 or uint16 RGB frames required");
    }
    if (num_frames == 0 || num_frames > 65536u) {
        throw std::invalid_argument("openfocus_c tiff ring: between 1 and 65536 frames required");
    }
    if (height <= 0 || width <= 0 || out_h <= 0 || out_w <= 0) {
        throw std::invalid_argument("openfocus_c tiff ring: invalid image geometry");
    }
    const size_t frame_bytes = static_cast<size_t>(height) * static_cast<size_t>(width)
        * 3u * static_cast<size_t>(itemsize);
    const int requested = producer_workers <= 0 ? 1 : producer_workers;
    const size_t worker_count = std::min<size_t>(
        static_cast<size_t>(requested), num_frames);
    WorkerScratchBuffers scratch(worker_count, frame_bytes);
    const auto produce_fn = [&](size_t frame, uint8_t* slot, size_t bytes, int worker) {
        (void)bytes;
        produce_tiff_frame_into_slot(
            specs, frame, slot, scratch.data(static_cast<size_t>(worker)),
            itemsize, height, width, out_h, out_w,
            minv + frame * 9u, gains + frame * 3u, wtab, allow_simd, warp_threads);
    };
    OpenFocusCRingSummary summary = fuse_openfocus_c_ring_impl(
        itemsize, num_frames, height, width, minv, gains, wtab, output,
        winner, out_h, out_w, smoothing, num_slots, producer_workers,
        fuse_threads, allow_simd, cancel_at, q0_override, t0_override,
        fc0_override, produce_fn, on_frame);
    summary.allocated_bytes += scratch.total_allocated_bytes();
    return summary;
}

}
