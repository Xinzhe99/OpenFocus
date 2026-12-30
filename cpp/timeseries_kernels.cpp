#include "timeseries_kernels.hpp"

#include "thread_pool.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <vector>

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

struct TemporalScratch {
    std::vector<int32_t> left;
    std::vector<int32_t> right;
    std::vector<int32_t> combined;
    std::vector<float> buf;
    std::vector<float> diff;
};

inline void split_neighbors_native(
    int32_t idx,
    int32_t total,
    const uint8_t* valid_mask,
    int32_t inner_gap,
    int32_t outer_radius,
    std::vector<int32_t>& left,
    std::vector<int32_t>& right
) {
    left.clear();
    right.clear();
    if (total <= 1) {
        return;
    }
    const int32_t left_lo = std::max<int32_t>(0, idx - outer_radius);
    const int32_t left_hi = std::max<int32_t>(0, idx - inner_gap);
    for (int32_t j = left_lo; j < left_hi; ++j) {
        if (valid_mask[j] != 0) {
            left.push_back(j);
        }
    }
    const int32_t right_lo = std::min<int32_t>(total, idx + inner_gap + 1);
    const int32_t right_hi = std::min<int32_t>(total, idx + outer_radius + 1);
    for (int32_t j = right_lo; j < right_hi; ++j) {
        if (valid_mask[j] != 0) {
            right.push_back(j);
        }
    }
    if (left.size() >= 2 && right.size() >= 2) {
        return;
    }
    // Near sequence boundaries shrink the guard gap to 1 so the available side
    // keeps enough clean samples and stays temporally close to idx.
    const int32_t gap = 1;
    left.clear();
    right.clear();
    const int32_t b_left_lo = std::max<int32_t>(0, idx - outer_radius);
    const int32_t b_left_hi = std::max<int32_t>(0, idx - gap);
    for (int32_t j = b_left_lo; j < b_left_hi; ++j) {
        if (valid_mask[j] != 0) {
            left.push_back(j);
        }
    }
    const int32_t b_right_lo = std::min<int32_t>(total, idx + gap + 1);
    const int32_t b_right_hi = std::min<int32_t>(total, idx + outer_radius + 1);
    for (int32_t j = b_right_lo; j < b_right_hi; ++j) {
        if (valid_mask[j] != 0) {
            right.push_back(j);
        }
    }
    if (left.size() + right.size() >= 3) {
        return;
    }
    left.clear();
    right.clear();
    const int32_t fb_lo = std::max<int32_t>(0, idx - outer_radius);
    const int32_t fb_hi = std::min<int32_t>(total, idx + outer_radius + 1);
    for (int32_t j = fb_lo; j < fb_hi; ++j) {
        if (j != idx && valid_mask[j] != 0) {
            left.push_back(j);
        }
    }
}

inline float median_from_cube(
    const uint8_t* cube,
    int64_t pixel_count,
    int64_t pixel,
    int32_t channel,
    const int32_t* idxs,
    int32_t n,
    float* buf
) {
    constexpr float kInv255 = 1.0f / 255.0f;
    for (int32_t k = 0; k < n; ++k) {
        const int64_t base = (static_cast<int64_t>(idxs[k]) * pixel_count + pixel) * 3;
        buf[k] = static_cast<float>(cube[base + channel]) * kInv255;
    }
    // Small fixed neighbor count: insertion sort beats std::sort overhead.
    for (int32_t k = 1; k < n; ++k) {
        const float key = buf[k];
        int32_t m = k - 1;
        while (m >= 0 && buf[m] > key) {
            buf[m + 1] = buf[m];
            --m;
        }
        buf[m + 1] = key;
    }
    if ((n & 1) != 0) {
        return buf[n >> 1];
    }
    return 0.5f * (buf[(n >> 1) - 1] + buf[n >> 1]);
}

inline void score_temporal_frame(
    int32_t i,
    int32_t total,
    int32_t height,
    int32_t width,
    const uint8_t* cube,
    const uint8_t* valid_mask,
    int32_t inner_gap,
    int32_t outer_radius,
    float* out_scores,
    TemporalScratch& scratch
) {
    if (valid_mask[i] == 0) {
        out_scores[i] = std::numeric_limits<float>::quiet_NaN();
        return;
    }
    const int64_t pixel_count = static_cast<int64_t>(height) * static_cast<int64_t>(width);
    split_neighbors_native(i, total, valid_mask, inner_gap, outer_radius, scratch.left, scratch.right);

    const bool two_sided = (scratch.left.size() >= 2 && scratch.right.size() >= 2);
    const int32_t* combined_idx = nullptr;
    int32_t combined_n = 0;
    if (!two_sided) {
        scratch.combined.clear();
        scratch.combined.insert(scratch.combined.end(), scratch.left.begin(), scratch.left.end());
        scratch.combined.insert(scratch.combined.end(), scratch.right.begin(), scratch.right.end());
        if (scratch.combined.empty()) {
            out_scores[i] = 0.0f;
            return;
        }
        combined_idx = scratch.combined.data();
        combined_n = static_cast<int32_t>(scratch.combined.size());
    }

    size_t need = two_sided
        ? std::max(scratch.left.size(), scratch.right.size())
        : static_cast<size_t>(combined_n);
    if (scratch.buf.size() < need) {
        scratch.buf.resize(need);
    }
    if (scratch.diff.size() != static_cast<size_t>(pixel_count)) {
        scratch.diff.resize(static_cast<size_t>(pixel_count));
    }

    const int64_t frame_base = static_cast<int64_t>(i) * pixel_count * 3;
    const int32_t left_n = static_cast<int32_t>(scratch.left.size());
    const int32_t right_n = static_cast<int32_t>(scratch.right.size());
    const int32_t* left_idx = scratch.left.data();
    const int32_t* right_idx = scratch.right.data();
    float* buf = scratch.buf.data();
    float* diff = scratch.diff.data();

    for (int64_t p = 0; p < pixel_count; ++p) {
        const int64_t frame_pixel = frame_base + p * 3;
        float abs_sum = 0.0f;
        for (int32_t c = 0; c < 3; ++c) {
            float ref;
            if (two_sided) {
                const float ml = median_from_cube(cube, pixel_count, p, c, left_idx, left_n, buf);
                const float mr = median_from_cube(cube, pixel_count, p, c, right_idx, right_n, buf);
                ref = 0.5f * (ml + mr);
            } else {
                ref = median_from_cube(cube, pixel_count, p, c, combined_idx, combined_n, buf);
            }
            const float val = static_cast<float>(cube[frame_pixel + c]) * (1.0f / 255.0f);
            abs_sum += std::fabs(val - ref);
        }
        diff[p] = abs_sum * (1.0f / 3.0f);
    }

    double sum = 0.0;
    for (int64_t p = 0; p < pixel_count; ++p) {
        sum += static_cast<double>(diff[p]);
    }
    const float mean_diff = static_cast<float>(sum / static_cast<double>(pixel_count));

    const double pos = 0.95 * static_cast<double>(pixel_count - 1);
    int64_t lo = static_cast<int64_t>(std::floor(pos));
    int64_t hi = static_cast<int64_t>(std::ceil(pos));
    lo = std::max<int64_t>(0, std::min<int64_t>(lo, pixel_count - 1));
    hi = std::max<int64_t>(0, std::min<int64_t>(hi, pixel_count - 1));
    auto begin = diff;
    std::nth_element(begin, begin + lo, begin + pixel_count);
    const float v_lo = diff[lo];
    float v_hi = v_lo;
    if (hi != lo) {
        std::nth_element(begin, begin + hi, begin + pixel_count);
        v_hi = diff[hi];
    }
    const double frac = pos - static_cast<double>(lo);
    const float p95_diff = static_cast<float>(
        static_cast<double>(v_lo)
        + (static_cast<double>(v_hi) - static_cast<double>(v_lo)) * frac
    );

    const float raw = 0.65f * p95_diff + 0.35f * mean_diff;
    const float scaled = raw * 220.0f;
    out_scores[i] = std::max(0.0f, std::min(100.0f, scaled));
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

int32_t of_timeseries_temporal_anomaly(
    const uint8_t* cube,
    const uint8_t* valid_mask,
    int32_t total,
    int32_t height,
    int32_t width,
    int32_t inner_gap,
    int32_t outer_radius,
    float* out_scores,
    int32_t num_threads
) {
    if (cube == nullptr || valid_mask == nullptr || out_scores == nullptr) {
        return -1;
    }
    if (total < 0 || height <= 0 || width <= 0 || inner_gap < 0 || outer_radius < 0) {
        return -2;
    }
    if (total == 0) {
        return 0;
    }
    if (total == 1) {
        out_scores[0] = (valid_mask[0] != 0)
            ? 0.0f
            : std::numeric_limits<float>::quiet_NaN();
        return 0;
    }

    const int workers = (total >= 16) ? clamp_threads(num_threads, total) : 1;
    std::vector<TemporalScratch> scratches(static_cast<size_t>(std::max(1, workers)));
    const size_t reserve_n = static_cast<size_t>(2 * outer_radius + 1);
    for (auto& scratch : scratches) {
        scratch.left.reserve(reserve_n);
        scratch.right.reserve(reserve_n);
        scratch.combined.reserve(reserve_n);
    }

    auto run_frames = [&](int slot, int64_t start, int64_t stop) {
        TemporalScratch& scratch = scratches[static_cast<size_t>(slot)];
        for (int64_t i = start; i < stop; ++i) {
            score_temporal_frame(
                static_cast<int32_t>(i),
                total,
                height,
                width,
                cube,
                valid_mask,
                inner_gap,
                outer_radius,
                out_scores,
                scratch
            );
        }
    };

    if (total >= 16) {
        parallel_bands_indexed(
            total,
            1,
            num_threads,
            [&](int slot, int64_t start, int64_t stop) {
                run_frames(slot, start, stop);
            }
        );
    } else {
        run_frames(0, 0, total);
    }
    return 0;
}

int32_t of_timeseries_blend_patch_u8(
    uint8_t* roi_bgr,
    int64_t roi_row_stride_elems,
    const void* fg_or_premul,
    const uint16_t* inv_alpha,
    int32_t inv_alpha_channels,
    int32_t height,
    int32_t width,
    bool is_premul_u8
) {
    if (roi_bgr == nullptr || fg_or_premul == nullptr || inv_alpha == nullptr) {
        return -1;
    }
    if (height <= 0 || width <= 0) {
        return 0;
    }
    const int64_t row_elems = static_cast<int64_t>(width) * 3;
    if (roi_row_stride_elems < row_elems) {
        return -2;
    }
    if (inv_alpha_channels != (is_premul_u8 ? 3 : 1)) {
        return -3;
    }
    const uint8_t* premul = static_cast<const uint8_t*>(fg_or_premul);
    for (int64_t y = 0; y < height; ++y) {
        uint8_t* roi = roi_bgr + y * roi_row_stride_elems;
        if (is_premul_u8) {
            const uint8_t* prow = premul + y * row_elems;
            const uint16_t* arow = inv_alpha + y * row_elems;
            for (int64_t i = 0; i < row_elems; ++i) {
                const uint32_t add = (static_cast<uint32_t>(roi[i]) * static_cast<uint32_t>(arow[i]) + 127u) / 255u;
                roi[i] = static_cast<uint8_t>(static_cast<uint32_t>(prow[i]) + add);
            }
        } else {
            const uint16_t* frow = static_cast<const uint16_t*>(fg_or_premul) + y * row_elems;
            const uint16_t* arow = inv_alpha + y * static_cast<int64_t>(width);
            for (int64_t x = 0; x < width; ++x) {
                const uint32_t inv = static_cast<uint32_t>(arow[x]);
                const int64_t off = x * 3;
                for (int c = 0; c < 3; ++c) {
                    const uint32_t v = static_cast<uint32_t>(frow[off + c])
                        + static_cast<uint32_t>(roi[off + c]) * inv + 127u;
                    roi[off + c] = static_cast<uint8_t>(v / 255u);
                }
            }
        }
    }
    return 0;
}

}  // namespace openfocus
