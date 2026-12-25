#include "mosaic_kernels.hpp"

#include "thread_pool.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <vector>

namespace openfocus {
namespace {

constexpr int64_t kParallelMinPixels = 16384;
constexpr int32_t kParallelMinRows = 64;
constexpr int64_t kBandRows = 64;

inline int argmin3(float c0, float c1, float c2, float& best) {
    if (std::isnan(c0)) {
        best = c0;
        return 0;
    }
    if (std::isnan(c1)) {
        best = c1;
        return 1;
    }
    if (std::isnan(c2)) {
        best = c2;
        return 2;
    }
    best = c0;
    int choice = 0;
    if (c1 < best) {
        best = c1;
        choice = 1;
    }
    if (c2 < best) {
        best = c2;
        choice = 2;
    }
    return choice;
}

inline int32_t argmin_row(const float* row, int32_t width) {
    int32_t best_idx = 0;
    float best_val = row[0];
    if (std::isnan(best_val)) {
        return 0;
    }
    for (int32_t x = 1; x < width; ++x) {
        const float v = row[x];
        if (std::isnan(v)) {
            return x;
        }
        if (v < best_val) {
            best_val = v;
            best_idx = x;
        }
    }
    return best_idx;
}

template <int32_t Mode>
void accumulate_sample_impl(
    const float* colors,
    const float* alpha,
    const float* weight,
    float* coverage,
    float* fallback,
    float* fallback_weight,
    uint16_t* contributors,
    float* reference,
    uint8_t* consistent,
    float* result,
    float* total,
    float* best,
    int32_t height,
    int32_t width,
    int32_t num_threads
) {
    (void)weight;
    (void)result;
    (void)total;
    (void)best;

    auto run_rows = [&](int64_t y0, int64_t y1) {
        const int64_t w64 = static_cast<int64_t>(width);
        for (int64_t y = y0; y < y1; ++y) {
            const int64_t row = y * w64;
            const int64_t row3 = row * 3;
            const float* col_r = colors + row3;
            const float* alp_r = alpha + row;
            [[maybe_unused]] const float* wgt_r =
                (Mode != MOSAIC_BLEND_MULTIBAND) ? (weight + row) : nullptr;
            float* cov_r = coverage + row;
            float* fb_r = fallback + row3;
            float* fbw_r = fallback_weight + row;
            uint16_t* cnt_r = contributors + row;
            float* ref_r = reference + row3;
            uint8_t* con_r = consistent + row;
            [[maybe_unused]] float* res_r =
                (Mode != MOSAIC_BLEND_MULTIBAND) ? (result + row3) : nullptr;
            [[maybe_unused]] float* tot_r =
                (Mode == MOSAIC_BLEND_FEATHER) ? (total + row) : nullptr;
            [[maybe_unused]] float* bst_r =
                (Mode == MOSAIC_BLEND_HARD) ? (best + row) : nullptr;

            for (int32_t x = 0; x < width; ++x) {
                const int64_t c = static_cast<int64_t>(x) * 3;
                const float a = alp_r[x];
                const float c0 = col_r[c + 0];
                const float c1 = col_r[c + 1];
                const float c2 = col_r[c + 2];

                cov_r[x] += (1.0f - cov_r[x]) * a;

                const bool visible = (a > 0.0f);
                if (visible) {
                    const uint16_t count = cnt_r[x];
                    if (count == 0) {
                        ref_r[c + 0] = c0;
                        ref_r[c + 1] = c1;
                        ref_r[c + 2] = c2;
                    } else if (con_r[x] != 0) {
                        if (!(c0 == ref_r[c + 0] && c1 == ref_r[c + 1] && c2 == ref_r[c + 2])) {
                            con_r[x] = 0;
                        }
                    }
                    cnt_r[x] = static_cast<uint16_t>(count + 1U);
                }

                fb_r[c + 0] += c0 * a;
                fb_r[c + 1] += c1 * a;
                fb_r[c + 2] += c2 * a;
                fbw_r[x] += a;

                if constexpr (Mode == MOSAIC_BLEND_FEATHER) {
                    const float eff = wgt_r[x] * a;
                    res_r[c + 0] += c0 * eff;
                    res_r[c + 1] += c1 * eff;
                    res_r[c + 2] += c2 * eff;
                    tot_r[x] += eff;
                } else if constexpr (Mode == MOSAIC_BLEND_HARD) {
                    const float score = wgt_r[x] * a;
                    if (visible && score > bst_r[x]) {
                        res_r[c + 0] = c0;
                        res_r[c + 1] = c1;
                        res_r[c + 2] = c2;
                        bst_r[x] = score;
                    }
                }
            }
        }
    };

    if (static_cast<int64_t>(height) * static_cast<int64_t>(width) >= kParallelMinPixels &&
        height >= kParallelMinRows) {
        parallel_bands(height, kBandRows, num_threads, run_rows);
    } else {
        run_rows(0, height);
    }
}

}  // namespace

int32_t of_mosaic_seam_dp(
    const float* cost,
    int32_t height,
    int32_t width,
    int32_t* out_path
) {
    if (cost == nullptr || out_path == nullptr) {
        return -1;
    }
    if (height < 0 || width < 0) {
        return -2;
    }
    if (height == 0) {
        return 0;
    }
    if (width == 0) {
        return -2;
    }

    const size_t w = static_cast<size_t>(width);
    const size_t h = static_cast<size_t>(height);
    std::vector<float> prev(cost, cost + w);
    if (height == 1) {
        out_path[0] = argmin_row(prev.data(), width);
        return 0;
    }

    constexpr float kInf = std::numeric_limits<float>::infinity();
    std::vector<float> curr(w);
    std::vector<int8_t> back(h * w, static_cast<int8_t>(0));

    for (int32_t y = 1; y < height; ++y) {
        const size_t row_off = static_cast<size_t>(y) * w;
        const float* cost_row = cost + row_off;
        int8_t* back_row = back.data() + row_off;
        bool any_finite = false;

        for (int32_t x = 0; x < width; ++x) {
            const float c0 = (x > 0) ? prev[static_cast<size_t>(x - 1)] : kInf;
            const float c1 = prev[static_cast<size_t>(x)];
            const float c2 = (x + 1 < width) ? prev[static_cast<size_t>(x + 1)] : kInf;
            float best = 0.0f;
            const int choice = argmin3(c0, c1, c2, best);
            const float val = cost_row[x] + best;
            curr[static_cast<size_t>(x)] = val;
            back_row[x] = static_cast<int8_t>(choice - 1);
            if (std::isfinite(val)) {
                any_finite = true;
            }
        }

        if (!any_finite) {
            std::copy(cost_row, cost_row + w, curr.data());
            std::fill(back_row, back_row + w, static_cast<int8_t>(0));
        }
        prev.swap(curr);
    }

    out_path[height - 1] = argmin_row(prev.data(), width);
    for (int32_t y = height - 1; y > 0; --y) {
        const int32_t cur_x = out_path[y];
        const int8_t step = back[static_cast<size_t>(y) * w + static_cast<size_t>(cur_x)];
        int32_t next_x = cur_x + static_cast<int32_t>(step);
        if (next_x < 0) {
            next_x = 0;
        } else if (next_x >= width) {
            next_x = width - 1;
        }
        out_path[y - 1] = next_x;
    }
    return 0;
}

int32_t of_mosaic_blend_accumulate_sample(
    const float* colors,
    const float* alpha,
    const float* weight,
    float* coverage,
    float* fallback,
    float* fallback_weight,
    uint16_t* contributors,
    float* reference,
    uint8_t* consistent,
    float* result,
    float* total,
    float* best,
    int32_t height,
    int32_t width,
    int32_t mode,
    int32_t num_threads
) {
    if (height < 0 || width < 0) {
        return -2;
    }
    if (mode != MOSAIC_BLEND_FEATHER && mode != MOSAIC_BLEND_HARD &&
        mode != MOSAIC_BLEND_MULTIBAND) {
        return -3;
    }
    if (height == 0 || width == 0) {
        return 0;
    }
    if (colors == nullptr || alpha == nullptr || coverage == nullptr || fallback == nullptr ||
        fallback_weight == nullptr || contributors == nullptr || reference == nullptr ||
        consistent == nullptr) {
        return -1;
    }
    if (mode == MOSAIC_BLEND_FEATHER) {
        if (weight == nullptr || result == nullptr || total == nullptr) {
            return -1;
        }
        accumulate_sample_impl<MOSAIC_BLEND_FEATHER>(
            colors, alpha, weight, coverage, fallback, fallback_weight,
            contributors, reference, consistent, result, total, best,
            height, width, num_threads
        );
        return 0;
    }
    if (mode == MOSAIC_BLEND_HARD) {
        if (weight == nullptr || result == nullptr || best == nullptr) {
            return -1;
        }
        accumulate_sample_impl<MOSAIC_BLEND_HARD>(
            colors, alpha, weight, coverage, fallback, fallback_weight,
            contributors, reference, consistent, result, total, best,
            height, width, num_threads
        );
        return 0;
    }
    accumulate_sample_impl<MOSAIC_BLEND_MULTIBAND>(
        colors, alpha, weight, coverage, fallback, fallback_weight,
        contributors, reference, consistent, result, total, best,
        height, width, num_threads
    );
    return 0;
}

int32_t of_mosaic_pyramid_accum_level(
    const float* layer,
    const float* weight,
    float* num,
    float* den,
    int32_t height,
    int32_t width,
    int32_t num_threads
) {
    if (height < 0 || width < 0) {
        return -2;
    }
    if (height == 0 || width == 0) {
        return 0;
    }
    if (layer == nullptr || weight == nullptr || num == nullptr || den == nullptr) {
        return -1;
    }

    auto run_rows = [&](int64_t y0, int64_t y1) {
        const int64_t w64 = static_cast<int64_t>(width);
        for (int64_t y = y0; y < y1; ++y) {
            const int64_t row = y * w64;
            const int64_t row3 = row * 3;
            const float* l_r = layer + row3;
            const float* w_r = weight + row;
            float* n_r = num + row3;
            float* d_r = den + row;
            for (int32_t x = 0; x < width; ++x) {
                const float w = w_r[x];
                const int64_t c = static_cast<int64_t>(x) * 3;
                n_r[c + 0] += l_r[c + 0] * w;
                n_r[c + 1] += l_r[c + 1] * w;
                n_r[c + 2] += l_r[c + 2] * w;
                d_r[x] += w;
            }
        }
    };

    if (static_cast<int64_t>(height) * static_cast<int64_t>(width) >= kParallelMinPixels &&
        height >= kParallelMinRows) {
        parallel_bands(height, kBandRows, num_threads, run_rows);
    } else {
        run_rows(0, height);
    }
    return 0;
}

}  // namespace openfocus
