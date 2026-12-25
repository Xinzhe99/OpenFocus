#include "timeseries_kernels.hpp"

#include "thread_pool.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>

namespace openfocus {
namespace {

inline uint8_t u16_to_display_u8(uint16_t v) {
    return static_cast<uint8_t>(((static_cast<uint32_t>(v) + 128u) * 65281u) >> 24);
}

inline uint8_t premul_u8(uint32_t c, uint32_t a) {
    return static_cast<uint8_t>((c * a + 127u) / 255u);
}

void to_bgr8_u8_rows(
    const uint8_t* src,
    int64_t src_row_stride,
    uint8_t* dst_bgr,
    int32_t width,
    int32_t channels,
    int64_t y0,
    int64_t y1
) {
    const int64_t dst_row_stride = static_cast<int64_t>(width) * 3;
    for (int64_t y = y0; y < y1; ++y) {
        const uint8_t* srow = src + y * src_row_stride;
        uint8_t* drow = dst_bgr + y * dst_row_stride;
        if (channels == 1) {
            for (int32_t x = 0; x < width; ++x) {
                const uint8_t g = srow[x];
                const int64_t di = static_cast<int64_t>(x) * 3;
                drow[di + 0] = g;
                drow[di + 1] = g;
                drow[di + 2] = g;
            }
        } else if (channels == 3) {
            std::memcpy(drow, srow, static_cast<size_t>(dst_row_stride));
        } else {
            for (int32_t x = 0; x < width; ++x) {
                const int64_t si = static_cast<int64_t>(x) * 4;
                const int64_t di = static_cast<int64_t>(x) * 3;
                const uint32_t a = static_cast<uint32_t>(srow[si + 3]);
                drow[di + 0] = premul_u8(static_cast<uint32_t>(srow[si + 0]), a);
                drow[di + 1] = premul_u8(static_cast<uint32_t>(srow[si + 1]), a);
                drow[di + 2] = premul_u8(static_cast<uint32_t>(srow[si + 2]), a);
            }
        }
    }
}

void to_bgr8_u16_rows(
    const uint16_t* src,
    int64_t src_row_stride,
    uint8_t* dst_bgr,
    int32_t width,
    int32_t channels,
    int64_t y0,
    int64_t y1
) {
    const int64_t dst_row_stride = static_cast<int64_t>(width) * 3;
    for (int64_t y = y0; y < y1; ++y) {
        const uint16_t* srow = src + y * src_row_stride;
        uint8_t* drow = dst_bgr + y * dst_row_stride;
        if (channels == 1) {
            for (int32_t x = 0; x < width; ++x) {
                const uint8_t g = u16_to_display_u8(srow[x]);
                const int64_t di = static_cast<int64_t>(x) * 3;
                drow[di + 0] = g;
                drow[di + 1] = g;
                drow[di + 2] = g;
            }
        } else if (channels == 3) {
            for (int64_t i = 0; i < dst_row_stride; ++i) {
                drow[i] = u16_to_display_u8(srow[i]);
            }
        } else {
            for (int32_t x = 0; x < width; ++x) {
                const int64_t si = static_cast<int64_t>(x) * 4;
                const int64_t di = static_cast<int64_t>(x) * 3;
                const uint32_t b = static_cast<uint32_t>(u16_to_display_u8(srow[si + 0]));
                const uint32_t g = static_cast<uint32_t>(u16_to_display_u8(srow[si + 1]));
                const uint32_t r = static_cast<uint32_t>(u16_to_display_u8(srow[si + 2]));
                const uint32_t a = static_cast<uint32_t>(u16_to_display_u8(srow[si + 3]));
                drow[di + 0] = premul_u8(b, a);
                drow[di + 1] = premul_u8(g, a);
                drow[di + 2] = premul_u8(r, a);
            }
        }
    }
}

inline void replicate_row_right(uint8_t* drow, int32_t comp_w, int32_t out_w) {
    if (out_w > comp_w && comp_w > 0) {
        const int64_t last_off = static_cast<int64_t>(comp_w - 1) * 3;
        const uint8_t b = drow[last_off + 0];
        const uint8_t g = drow[last_off + 1];
        const uint8_t r = drow[last_off + 2];
        for (int32_t x = comp_w; x < out_w; ++x) {
            const int64_t off = static_cast<int64_t>(x) * 3;
            drow[off + 0] = b;
            drow[off + 1] = g;
            drow[off + 2] = r;
        }
    }
}

}  // namespace

int32_t of_timeseries_to_bgr8(
    const void* src,
    int64_t src_row_stride_elems,
    uint8_t* dst_bgr,
    int32_t height,
    int32_t width,
    int32_t channels,
    int32_t elem_kind,
    int32_t num_threads
) {
    if (src == nullptr || dst_bgr == nullptr) {
        return -1;
    }
    if (height <= 0 || width <= 0) {
        return 0;
    }
    if (channels != 1 && channels != 3 && channels != 4) {
        return -2;
    }
    const int64_t min_stride = static_cast<int64_t>(width) * static_cast<int64_t>(channels);
    if (src_row_stride_elems < min_stride) {
        return -3;
    }
    if (elem_kind != TIMESERIES_U8 && elem_kind != TIMESERIES_U16) {
        return -4;
    }

    auto run_rows = [&](int64_t y0, int64_t y1) {
        if (elem_kind == TIMESERIES_U8) {
            to_bgr8_u8_rows(
                static_cast<const uint8_t*>(src),
                src_row_stride_elems,
                dst_bgr,
                width,
                channels,
                y0,
                y1
            );
        } else {
            to_bgr8_u16_rows(
                static_cast<const uint16_t*>(src),
                src_row_stride_elems,
                dst_bgr,
                width,
                channels,
                y0,
                y1
            );
        }
    };

    if (static_cast<int64_t>(height) * static_cast<int64_t>(width) >= 65536 && height >= 64) {
        parallel_bands(height, 64, num_threads, run_rows);
    } else {
        run_rows(0, height);
    }
    return 0;
}

int32_t of_timeseries_compose(
    const uint8_t* raw_bgr,
    const uint8_t* fused_bgr,
    uint8_t* out_bgr,
    int32_t pw,
    int32_t ph,
    int32_t out_w,
    int32_t out_h,
    int32_t layout_id,
    int32_t gap,
    float split,
    bool swap_sides,
    int32_t num_threads
) {
    if (out_bgr == nullptr || pw <= 0 || ph <= 0 || out_w <= 0 || out_h <= 0 || gap < 0) {
        return -1;
    }
    if (layout_id < TIMESERIES_LAYOUT_SIDE_BY_SIDE || layout_id > TIMESERIES_LAYOUT_FUSED_ONLY) {
        return -2;
    }

    const bool need_both = (
        layout_id == TIMESERIES_LAYOUT_SIDE_BY_SIDE
        || layout_id == TIMESERIES_LAYOUT_TOP_BOTTOM
        || layout_id == TIMESERIES_LAYOUT_WIPE
    );
    if (need_both && (raw_bgr == nullptr || fused_bgr == nullptr)) {
        return -1;
    }
    if (layout_id == TIMESERIES_LAYOUT_RAW_ONLY && raw_bgr == nullptr) {
        return -1;
    }
    if (layout_id == TIMESERIES_LAYOUT_FUSED_ONLY && fused_bgr == nullptr) {
        return -1;
    }

    const int64_t comp_w64 = (layout_id == TIMESERIES_LAYOUT_SIDE_BY_SIDE)
        ? (static_cast<int64_t>(pw) * 2 + static_cast<int64_t>(gap))
        : static_cast<int64_t>(pw);
    const int64_t comp_h64 = (layout_id == TIMESERIES_LAYOUT_TOP_BOTTOM)
        ? (static_cast<int64_t>(ph) * 2 + static_cast<int64_t>(gap))
        : static_cast<int64_t>(ph);
    if (static_cast<int64_t>(out_w) < comp_w64 || static_cast<int64_t>(out_h) < comp_h64) {
        return -3;
    }

    const int32_t comp_w = static_cast<int32_t>(comp_w64);
    const int32_t comp_h = static_cast<int32_t>(comp_h64);
    const uint8_t* first = swap_sides ? fused_bgr : raw_bgr;
    const uint8_t* second = swap_sides ? raw_bgr : fused_bgr;
    const int64_t panel_row_bytes = static_cast<int64_t>(pw) * 3;
    const int64_t out_row_bytes = static_cast<int64_t>(out_w) * 3;

    const int32_t div_core = std::max<int32_t>(2, gap / 2);
    const int32_t div_start = (gap >= 2) ? ((gap - div_core) / 2) : 0;
    const int32_t div_end = (gap >= 2) ? std::min<int32_t>(gap, div_start + div_core) : 0;

    int32_t wipe_x = 0;
    int32_t wipe_dark_lo = 0;
    int32_t wipe_dark_hi = 0;
    int32_t wipe_bright_lo = 0;
    int32_t wipe_bright_hi = 0;
    if (layout_id == TIMESERIES_LAYOUT_WIPE) {
        const double s = std::isfinite(split) ? static_cast<double>(split) : 0.0;
        const double clamped = s < 0.0 ? 0.0 : (s > 1.0 ? 1.0 : s);
        wipe_x = static_cast<int32_t>(std::nearbyint(clamped * static_cast<double>(pw)));
        if (wipe_x < 0) wipe_x = 0;
        if (wipe_x > pw) wipe_x = pw;
        const int32_t line = std::max<int32_t>(2, gap / 2);
        const int32_t half_lo = line / 2;
        const int32_t half_hi = (line + 1) / 2;
        wipe_dark_lo = std::max<int32_t>(0, wipe_x - half_lo - 1);
        wipe_dark_hi = std::min<int32_t>(pw, wipe_x + half_hi + 1);
        wipe_bright_lo = std::max<int32_t>(0, wipe_x - half_lo);
        wipe_bright_hi = std::min<int32_t>(pw, wipe_x + half_hi);
    }

    auto run_rows = [&](int64_t y0, int64_t y1) {
        if (layout_id == TIMESERIES_LAYOUT_SIDE_BY_SIDE) {
            const size_t gap_bytes = static_cast<size_t>(gap) * 3u;
            const size_t core_bytes = static_cast<size_t>(div_end - div_start) * 3u;
            const int64_t gap_off = panel_row_bytes;
            const int64_t core_off = static_cast<int64_t>(pw + div_start) * 3;
            const int64_t second_off = static_cast<int64_t>(pw + gap) * 3;
            for (int64_t y = y0; y < y1; ++y) {
                uint8_t* drow = out_bgr + y * out_row_bytes;
                std::memcpy(drow, first + y * panel_row_bytes, static_cast<size_t>(panel_row_bytes));
                if (gap_bytes > 0) {
                    std::memset(drow + gap_off, 28, gap_bytes);
                    if (core_bytes > 0) {
                        std::memset(drow + core_off, 235, core_bytes);
                    }
                }
                std::memcpy(drow + second_off, second + y * panel_row_bytes, static_cast<size_t>(panel_row_bytes));
                replicate_row_right(drow, comp_w, out_w);
            }
        } else if (layout_id == TIMESERIES_LAYOUT_TOP_BOTTOM) {
            const int64_t ph64 = static_cast<int64_t>(ph);
            const int64_t gap64 = static_cast<int64_t>(gap);
            for (int64_t y = y0; y < y1; ++y) {
                uint8_t* drow = out_bgr + y * out_row_bytes;
                if (y < ph64) {
                    std::memcpy(drow, first + y * panel_row_bytes, static_cast<size_t>(panel_row_bytes));
                } else if (y < ph64 + gap64) {
                    const int32_t dy = static_cast<int32_t>(y - ph64);
                    const uint8_t fill = (gap >= 2 && dy >= div_start && dy < div_end) ? 235u : 28u;
                    std::memset(drow, fill, static_cast<size_t>(panel_row_bytes));
                } else {
                    const int64_t sy = y - (ph64 + gap64);
                    std::memcpy(drow, second + sy * panel_row_bytes, static_cast<size_t>(panel_row_bytes));
                }
                replicate_row_right(drow, comp_w, out_w);
            }
        } else if (layout_id == TIMESERIES_LAYOUT_WIPE) {
            const size_t left_bytes = static_cast<size_t>(wipe_x) * 3u;
            const size_t right_bytes = static_cast<size_t>(pw - wipe_x) * 3u;
            const int64_t dark_off = static_cast<int64_t>(wipe_dark_lo) * 3;
            const size_t dark_bytes = static_cast<size_t>(wipe_dark_hi - wipe_dark_lo) * 3u;
            const int64_t bright_off = static_cast<int64_t>(wipe_bright_lo) * 3;
            const size_t bright_bytes = static_cast<size_t>(wipe_bright_hi - wipe_bright_lo) * 3u;
            for (int64_t y = y0; y < y1; ++y) {
                uint8_t* drow = out_bgr + y * out_row_bytes;
                if (left_bytes > 0) {
                    std::memcpy(drow, first + y * panel_row_bytes, left_bytes);
                }
                if (right_bytes > 0) {
                    std::memcpy(drow + left_bytes, second + y * panel_row_bytes + left_bytes, right_bytes);
                }
                if (dark_bytes > 0) {
                    std::memset(drow + dark_off, 28, dark_bytes);
                }
                if (bright_bytes > 0) {
                    std::memset(drow + bright_off, 245, bright_bytes);
                }
                replicate_row_right(drow, comp_w, out_w);
            }
        } else {
            const uint8_t* src_panel = (layout_id == TIMESERIES_LAYOUT_RAW_ONLY) ? raw_bgr : fused_bgr;
            for (int64_t y = y0; y < y1; ++y) {
                uint8_t* drow = out_bgr + y * out_row_bytes;
                std::memcpy(drow, src_panel + y * panel_row_bytes, static_cast<size_t>(panel_row_bytes));
                replicate_row_right(drow, comp_w, out_w);
            }
        }
    };

    if (static_cast<int64_t>(comp_h) * static_cast<int64_t>(comp_w) >= 65536 && comp_h >= 64) {
        parallel_bands(comp_h, 64, num_threads, run_rows);
    } else {
        run_rows(0, comp_h);
    }

    if (out_h > comp_h && comp_h > 0) {
        const uint8_t* last_row = out_bgr + static_cast<int64_t>(comp_h - 1) * out_row_bytes;
        for (int32_t y = comp_h; y < out_h; ++y) {
            std::memcpy(out_bgr + static_cast<int64_t>(y) * out_row_bytes, last_row, static_cast<size_t>(out_row_bytes));
        }
    }
    return 0;
}

int32_t of_adaptive_pair_similarity(
    const float* c1,
    const float* c2,
    int32_t height,
    int32_t width,
    const float* hist1,
    const float* hist2,
    int32_t hist_len,
    float aspect1,
    float aspect2,
    float* out_score
) {
    if (c1 == nullptr || c2 == nullptr || out_score == nullptr) {
        return -1;
    }
    if (height < 5 || width < 5) {
        return -2;
    }
    if (hist_len < 0 || (hist_len > 0 && (hist1 == nullptr || hist2 == nullptr))) {
        return -3;
    }
    if (!std::isfinite(aspect1) || !std::isfinite(aspect2) || aspect1 < 0.0f || aspect2 < 0.0f) {
        return -4;
    }

    const int32_t ih = height - 4;
    const int32_t iw = width - 4;
    const int64_t n = static_cast<int64_t>(ih) * static_cast<int64_t>(iw);
    const double inv_n = 1.0 / static_cast<double>(n);
    const int64_t row_stride = static_cast<int64_t>(width) * 3;

    double sum_a0 = 0.0;
    double sum_a1 = 0.0;
    double sum_a2 = 0.0;
    for (int32_t iy = 0; iy < ih; ++iy) {
        const float* arow = c1 + static_cast<int64_t>(iy + 2) * row_stride + 6;
        for (int32_t ix = 0; ix < iw; ++ix) {
            const int64_t off = static_cast<int64_t>(ix) * 3;
            sum_a0 += static_cast<double>(arow[off + 0]);
            sum_a1 += static_cast<double>(arow[off + 1]);
            sum_a2 += static_cast<double>(arow[off + 2]);
        }
    }
    const double mean_a0 = sum_a0 * inv_n;
    const double mean_a1 = sum_a1 * inv_n;
    const double mean_a2 = sum_a2 * inv_n;

    double a_L2 = 0.0;
    double a_ab2 = 0.0;
    for (int32_t iy = 0; iy < ih; ++iy) {
        const float* arow = c1 + static_cast<int64_t>(iy + 2) * row_stride + 6;
        for (int32_t ix = 0; ix < iw; ++ix) {
            const int64_t off = static_cast<int64_t>(ix) * 3;
            const double d0 = static_cast<double>(arow[off + 0]) - mean_a0;
            const double d1 = static_cast<double>(arow[off + 1]) - mean_a1;
            const double d2 = static_cast<double>(arow[off + 2]) - mean_a2;
            a_L2 += d0 * d0;
            a_ab2 += d1 * d1 + d2 * d2;
        }
    }
    const double a_norm = std::sqrt(a_L2 + 4.0 * a_ab2);
    const double a_ab_norm = std::sqrt(a_ab2);

    constexpr int32_t kShifts[3] = {-2, 0, 2};
    double best_spatial = -1.0;
    double best_structure = 0.0;
    double b_center_norm = 0.0;

    for (int32_t dy : kShifts) {
        for (int32_t dx : kShifts) {
            const int64_t by_base = static_cast<int64_t>(2 + dy);
            const int64_t bx_off = static_cast<int64_t>(2 + dx) * 3;

            double sum_b0 = 0.0;
            double sum_b1 = 0.0;
            double sum_b2 = 0.0;
            double abs_L = 0.0;
            double abs_ab = 0.0;
            for (int32_t iy = 0; iy < ih; ++iy) {
                const float* arow = c1 + static_cast<int64_t>(iy + 2) * row_stride + 6;
                const float* brow = c2 + (by_base + static_cast<int64_t>(iy)) * row_stride + bx_off;
                for (int32_t ix = 0; ix < iw; ++ix) {
                    const int64_t off = static_cast<int64_t>(ix) * 3;
                    const double a0 = static_cast<double>(arow[off + 0]);
                    const double a1 = static_cast<double>(arow[off + 1]);
                    const double a2 = static_cast<double>(arow[off + 2]);
                    const double b0 = static_cast<double>(brow[off + 0]);
                    const double b1 = static_cast<double>(brow[off + 1]);
                    const double b2 = static_cast<double>(brow[off + 2]);
                    sum_b0 += b0;
                    sum_b1 += b1;
                    sum_b2 += b2;
                    abs_L += std::fabs(a0 - b0);
                    abs_ab += std::fabs(a1 - b1) + std::fabs(a2 - b2);
                }
            }

            const double mean_b0 = sum_b0 * inv_n;
            const double mean_b1 = sum_b1 * inv_n;
            const double mean_b2 = sum_b2 * inv_n;

            double b_L2 = 0.0;
            double b_ab2 = 0.0;
            double dot_L = 0.0;
            double dot_ab = 0.0;
            for (int32_t iy = 0; iy < ih; ++iy) {
                const float* arow = c1 + static_cast<int64_t>(iy + 2) * row_stride + 6;
                const float* brow = c2 + (by_base + static_cast<int64_t>(iy)) * row_stride + bx_off;
                for (int32_t ix = 0; ix < iw; ++ix) {
                    const int64_t off = static_cast<int64_t>(ix) * 3;
                    const double da0 = static_cast<double>(arow[off + 0]) - mean_a0;
                    const double da1 = static_cast<double>(arow[off + 1]) - mean_a1;
                    const double da2 = static_cast<double>(arow[off + 2]) - mean_a2;
                    const double db0 = static_cast<double>(brow[off + 0]) - mean_b0;
                    const double db1 = static_cast<double>(brow[off + 1]) - mean_b1;
                    const double db2 = static_cast<double>(brow[off + 2]) - mean_b2;
                    b_L2 += db0 * db0;
                    b_ab2 += db1 * db1 + db2 * db2;
                    dot_L += da0 * db0;
                    dot_ab += da1 * db1 + da2 * db2;
                }
            }

            if (dy == 0 && dx == 0) {
                b_center_norm = std::sqrt(b_L2 + b_ab2);
            }

            const double b_norm = std::sqrt(b_L2 + 4.0 * b_ab2);
            double ncc_lab;
            if (a_norm < 120.0 && b_norm < 120.0) {
                ncc_lab = 0.95;
            } else {
                const double dot_lab = dot_L + 4.0 * dot_ab;
                ncc_lab = std::max(0.0, dot_lab / (a_norm * b_norm + 1e-6));
            }

            const double b_ab_norm = std::sqrt(b_ab2);
            const double max_ab = std::max(a_ab_norm, b_ab_norm);
            double chroma_struct;
            if (max_ab > 120.0) {
                const double ab_cos = std::max(0.0, dot_ab / (a_ab_norm * b_ab_norm + 1e-6));
                const double min_ab = std::min(a_ab_norm, b_ab_norm);
                chroma_struct = 0.70 * ab_cos + 0.30 * min_ab / (max_ab + 1e-6);
            } else {
                chroma_struct = 1.0;
            }

            const double luma_sim = std::max(0.0, 1.0 - (abs_L * inv_n) / 90.0);
            const double chroma_abs = std::max(0.0, 1.0 - (abs_ab * (0.5 * inv_n)) / 30.0);
            const double spatial = (
                0.50 * ncc_lab
                + 0.25 * chroma_struct
                + 0.15 * chroma_abs
                + 0.10 * luma_sim
            );
            if (spatial > best_spatial) {
                best_spatial = spatial;
                best_structure = std::min(ncc_lab, 0.50 * ncc_lab + 0.50 * chroma_struct);
            }
        }
    }

    double hist_sim = 0.0;
    for (int32_t i = 0; i < hist_len; ++i) {
        const double h1 = static_cast<double>(hist1[i]);
        const double h2 = static_cast<double>(hist2[i]);
        hist_sim += (h1 < h2) ? h1 : h2;
    }

    double sim = 0.78 * best_spatial + 0.22 * hist_sim;
    if (a_norm > 200.0 && b_center_norm > 200.0) {
        sim = std::min(sim, 0.55 * best_structure + 0.45 * sim);
    }

    const double ar_ratio = std::fabs(std::log(
        (static_cast<double>(aspect1) + 1e-6) / (static_cast<double>(aspect2) + 1e-6)
    ));
    if (ar_ratio > 0.15) {
        sim *= std::max(0.20, 1.0 - ar_ratio);
    }
    sim = std::max(0.0, std::min(1.0, sim));
    *out_score = static_cast<float>(sim);
    return 0;
}

}  // namespace openfocus
