#include "canvas_engine.hpp"

#include "thread_pool.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <vector>

#if defined(__SSE2__) || defined(_M_X64) || (defined(_M_IX86_FP) && _M_IX86_FP >= 2)
#include <emmintrin.h>
#define OPENFOCUS_CANVAS_SSE2 1
#else
#define OPENFOCUS_CANVAS_SSE2 0
#endif

namespace openfocus {
namespace canvas {
namespace {

constexpr double kPi = 3.14159265358979323846;
constexpr double kFp32Scale = 4294967296.0;  // 2^32
constexpr int64_t kParallelPixelThreshold = 131072;  // 362x362
constexpr int32_t kCosLutSize = 1024;

inline int64_t compute_band_size(int64_t rows, int num_threads) noexcept {
    const int workers = openfocus::clamp_threads(num_threads, rows);
    const int64_t chunks = static_cast<int64_t>(workers) * 2;
    return std::max<int64_t>(32, (rows + chunks - 1) / chunks);
}

const std::array<float, kCosLutSize + 1>& cosine_falloff_lut() noexcept {
    static const std::array<float, kCosLutSize + 1> lut = []() {
        std::array<float, kCosLutSize + 1> table{};
        for (int32_t i = 0; i <= kCosLutSize; ++i) {
            const double t = static_cast<double>(i) / static_cast<double>(kCosLutSize);
            table[static_cast<size_t>(i)] = static_cast<float>(0.5 * (1.0 + std::cos(kPi * t)));
        }
        table[0] = 1.0f;
        table[static_cast<size_t>(kCosLutSize)] = 0.0f;
        return table;
    }();
    return lut;
}

inline uint32_t load_u32(const uint8_t* ptr) noexcept {
    uint32_t v = 0;
    std::memcpy(&v, ptr, sizeof(uint32_t));
    return v;
}

inline void store_u32(uint8_t* ptr, uint32_t v) noexcept {
    std::memcpy(ptr, &v, sizeof(uint32_t));
}

inline uint8_t u16_to_u8(uint16_t v) noexcept {
    return static_cast<uint8_t>((static_cast<uint32_t>(v) + 128u) / 257u);
}

inline uint32_t pack_bgra(uint8_t b, uint8_t g, uint8_t r, uint8_t a) noexcept {
    return static_cast<uint32_t>(b) |
           (static_cast<uint32_t>(g) << 8) |
           (static_cast<uint32_t>(r) << 16) |
           (static_cast<uint32_t>(a) << 24);
}

inline uint32_t avg4_bgra(uint32_t p00, uint32_t p01, uint32_t p10, uint32_t p11) noexcept {
    const uint32_t rb = ((p00 & 0x00FF00FFu) + (p01 & 0x00FF00FFu) +
                         (p10 & 0x00FF00FFu) + (p11 & 0x00FF00FFu) + 0x00020002u) >> 2;
    const uint32_t ga = (((p00 >> 8) & 0x00FF00FFu) + ((p01 >> 8) & 0x00FF00FFu) +
                         ((p10 >> 8) & 0x00FF00FFu) + ((p11 >> 8) & 0x00FF00FFu) + 0x00020002u) >> 2;
    return (rb & 0x00FF00FFu) | ((ga & 0x00FF00FFu) << 8);
}

inline uint32_t avg2_bgra(uint32_t p0, uint32_t p1) noexcept {
    const uint32_t rb = ((p0 & 0x00FF00FFu) + (p1 & 0x00FF00FFu) + 0x00010001u) >> 1;
    const uint32_t ga = (((p0 >> 8) & 0x00FF00FFu) + ((p1 >> 8) & 0x00FF00FFu) + 0x00010001u) >> 1;
    return (rb & 0x00FF00FFu) | ((ga & 0x00FF00FFu) << 8);
}

inline uint32_t lerp_bgra_u8(uint32_t p0, uint32_t p1, uint32_t w, uint32_t iw) noexcept {
    const uint32_t rb = ((p0 & 0x00FF00FFu) * iw + (p1 & 0x00FF00FFu) * w + 0x00800080u) >> 8;
    const uint32_t ga = (((p0 >> 8) & 0x00FF00FFu) * iw + ((p1 >> 8) & 0x00FF00FFu) * w + 0x00800080u) >> 8;
    return (rb & 0x00FF00FFu) | ((ga & 0x00FF00FFu) << 8);
}

inline uint32_t bilerp_bgra_u8(
    uint32_t p00,
    uint32_t p01,
    uint32_t p10,
    uint32_t p11,
    uint32_t wx,
    uint32_t iwx,
    uint32_t wy,
    uint32_t iwy
) noexcept {
    const uint32_t rb0 = ((p00 & 0x00FF00FFu) * iwx + (p01 & 0x00FF00FFu) * wx + 0x00800080u) >> 8;
    const uint32_t ga0 = (((p00 >> 8) & 0x00FF00FFu) * iwx + ((p01 >> 8) & 0x00FF00FFu) * wx + 0x00800080u) >> 8;
    const uint32_t rb1 = ((p10 & 0x00FF00FFu) * iwx + (p11 & 0x00FF00FFu) * wx + 0x00800080u) >> 8;
    const uint32_t ga1 = (((p10 >> 8) & 0x00FF00FFu) * iwx + ((p11 >> 8) & 0x00FF00FFu) * wx + 0x00800080u) >> 8;
    const uint32_t rb = ((rb0 & 0x00FF00FFu) * iwy + (rb1 & 0x00FF00FFu) * wy + 0x00800080u) >> 8;
    const uint32_t ga = ((ga0 & 0x00FF00FFu) * iwy + (ga1 & 0x00FF00FFu) * wy + 0x00800080u) >> 8;
    return (rb & 0x00FF00FFu) | ((ga & 0x00FF00FFu) << 8);
}

inline void fill_u32_span(uint8_t* dst_row, int32_t x0, int32_t x1, uint32_t color) noexcept {
    if (x0 >= x1) {
        return;
    }
    uint8_t* p = dst_row + static_cast<size_t>(x0) * 4u;
    const int32_t count = x1 - x0;
    for (int32_t i = 0; i < count; ++i) {
        store_u32(p + static_cast<size_t>(i) * 4u, color);
    }
}

void validate_build_args(
    const void* src,
    int32_t width,
    int32_t height,
    int64_t row_stride,
    int32_t channels,
    int32_t min_dim
) {
    if (src == nullptr) {
        throw std::invalid_argument("DisplayPyramid source pointer must not be null");
    }
    if (width <= 0 || height <= 0) {
        throw std::invalid_argument("DisplayPyramid dimensions must be positive");
    }
    if (min_dim < 1) {
        throw std::invalid_argument("DisplayPyramid min_dim must be >= 1");
    }
    const int64_t min_stride = static_cast<int64_t>(width) * static_cast<int64_t>(channels);
    if (row_stride < min_stride) {
        throw std::invalid_argument("DisplayPyramid row stride is smaller than width * channels");
    }
}

void convert_rect_u8_to_bgra(
    const uint8_t* src,
    int64_t src_row_stride_bytes,
    PixelFormat format,
    uint8_t* dst_bgra,
    int32_t dst_width,
    DirtyRect rect,
    int num_threads
) {
    const int32_t x0 = rect.x0;
    const int32_t y0 = rect.y0;
    const int32_t x1 = rect.x1;
    const int32_t y1 = rect.y1;
    const int32_t rw = x1 - x0;
    const int32_t rh = y1 - y0;
    if (rw <= 0 || rh <= 0) {
        return;
    }
    const size_t dst_stride = static_cast<size_t>(dst_width) * 4u;

    auto convert_rows = [&](int64_t r_start, int64_t r_stop) {
        for (int64_t r = r_start; r < r_stop; ++r) {
            const int32_t y = y0 + static_cast<int32_t>(r);
            const uint8_t* srow = src + static_cast<size_t>(y) * static_cast<size_t>(src_row_stride_bytes);
            uint8_t* drow = dst_bgra + static_cast<size_t>(y) * dst_stride + static_cast<size_t>(x0) * 4u;
            switch (format) {
                case PixelFormat::BGR: {
                    const uint8_t* sp = srow + static_cast<size_t>(x0) * 3u;
                    for (int32_t i = 0; i < rw; ++i) {
                        store_u32(
                            drow + static_cast<size_t>(i) * 4u,
                            pack_bgra(sp[0], sp[1], sp[2], 255u)
                        );
                        sp += 3;
                    }
                    break;
                }
                case PixelFormat::RGB: {
                    const uint8_t* sp = srow + static_cast<size_t>(x0) * 3u;
                    for (int32_t i = 0; i < rw; ++i) {
                        store_u32(
                            drow + static_cast<size_t>(i) * 4u,
                            pack_bgra(sp[2], sp[1], sp[0], 255u)
                        );
                        sp += 3;
                    }
                    break;
                }
                case PixelFormat::BGRA: {
                    std::memcpy(
                        drow,
                        srow + static_cast<size_t>(x0) * 4u,
                        static_cast<size_t>(rw) * 4u
                    );
                    break;
                }
                case PixelFormat::RGBA: {
                    const uint8_t* sp = srow + static_cast<size_t>(x0) * 4u;
                    for (int32_t i = 0; i < rw; ++i) {
                        store_u32(
                            drow + static_cast<size_t>(i) * 4u,
                            pack_bgra(sp[2], sp[1], sp[0], sp[3])
                        );
                        sp += 4;
                    }
                    break;
                }
                case PixelFormat::GRAY: {
                    const uint8_t* sp = srow + static_cast<size_t>(x0);
                    for (int32_t i = 0; i < rw; ++i) {
                        const uint8_t g = sp[i];
                        store_u32(drow + static_cast<size_t>(i) * 4u, pack_bgra(g, g, g, 255u));
                    }
                    break;
                }
            }
        }
    };

    const int64_t pixels = static_cast<int64_t>(rw) * static_cast<int64_t>(rh);
    if (pixels >= kParallelPixelThreshold && rh >= 32) {
        const int64_t band = compute_band_size(rh, num_threads);
        openfocus::parallel_for(rh, band, num_threads, convert_rows);
    } else {
        convert_rows(0, rh);
    }
}

void convert_rect_u16_to_bgra(
    const uint16_t* src,
    int64_t src_row_stride_elems,
    PixelFormat format,
    uint8_t* dst_bgra,
    int32_t dst_width,
    DirtyRect rect,
    int num_threads
) {
    const int32_t x0 = rect.x0;
    const int32_t y0 = rect.y0;
    const int32_t x1 = rect.x1;
    const int32_t y1 = rect.y1;
    const int32_t rw = x1 - x0;
    const int32_t rh = y1 - y0;
    if (rw <= 0 || rh <= 0) {
        return;
    }
    const size_t dst_stride = static_cast<size_t>(dst_width) * 4u;

    auto convert_rows = [&](int64_t r_start, int64_t r_stop) {
        for (int64_t r = r_start; r < r_stop; ++r) {
            const int32_t y = y0 + static_cast<int32_t>(r);
            const uint16_t* srow = src + static_cast<size_t>(y) * static_cast<size_t>(src_row_stride_elems);
            uint8_t* drow = dst_bgra + static_cast<size_t>(y) * dst_stride + static_cast<size_t>(x0) * 4u;
            switch (format) {
                case PixelFormat::BGR: {
                    const uint16_t* sp = srow + static_cast<size_t>(x0) * 3u;
                    for (int32_t i = 0; i < rw; ++i) {
                        store_u32(
                            drow + static_cast<size_t>(i) * 4u,
                            pack_bgra(u16_to_u8(sp[0]), u16_to_u8(sp[1]), u16_to_u8(sp[2]), 255u)
                        );
                        sp += 3;
                    }
                    break;
                }
                case PixelFormat::RGB: {
                    const uint16_t* sp = srow + static_cast<size_t>(x0) * 3u;
                    for (int32_t i = 0; i < rw; ++i) {
                        store_u32(
                            drow + static_cast<size_t>(i) * 4u,
                            pack_bgra(u16_to_u8(sp[2]), u16_to_u8(sp[1]), u16_to_u8(sp[0]), 255u)
                        );
                        sp += 3;
                    }
                    break;
                }
                case PixelFormat::BGRA: {
                    const uint16_t* sp = srow + static_cast<size_t>(x0) * 4u;
                    for (int32_t i = 0; i < rw; ++i) {
                        store_u32(
                            drow + static_cast<size_t>(i) * 4u,
                            pack_bgra(
                                u16_to_u8(sp[0]),
                                u16_to_u8(sp[1]),
                                u16_to_u8(sp[2]),
                                u16_to_u8(sp[3])
                            )
                        );
                        sp += 4;
                    }
                    break;
                }
                case PixelFormat::RGBA: {
                    const uint16_t* sp = srow + static_cast<size_t>(x0) * 4u;
                    for (int32_t i = 0; i < rw; ++i) {
                        store_u32(
                            drow + static_cast<size_t>(i) * 4u,
                            pack_bgra(
                                u16_to_u8(sp[2]),
                                u16_to_u8(sp[1]),
                                u16_to_u8(sp[0]),
                                u16_to_u8(sp[3])
                            )
                        );
                        sp += 4;
                    }
                    break;
                }
                case PixelFormat::GRAY: {
                    const uint16_t* sp = srow + static_cast<size_t>(x0);
                    for (int32_t i = 0; i < rw; ++i) {
                        const uint8_t g = u16_to_u8(sp[i]);
                        store_u32(drow + static_cast<size_t>(i) * 4u, pack_bgra(g, g, g, 255u));
                    }
                    break;
                }
            }
        }
    };

    const int64_t pixels = static_cast<int64_t>(rw) * static_cast<int64_t>(rh);
    if (pixels >= kParallelPixelThreshold && rh >= 32) {
        const int64_t band = compute_band_size(rh, num_threads);
        openfocus::parallel_for(rh, band, num_threads, convert_rows);
    } else {
        convert_rows(0, rh);
    }
}

struct SamplingPlan {
    const PyramidLevel* lvl = nullptr;
    int32_t full_w = 0;
    int32_t full_h = 0;
    int32_t lw = 0;
    int32_t lh = 0;
    double src_x = 0.0;
    double src_y = 0.0;
    double zoom = 1.0;
    double inv_zoom = 1.0;
    double scale_x = 1.0;
    double scale_y = 1.0;
    bool nearest = false;
    uint32_t bg_u32 = 0;
    int32_t vy_start = 0;
    int32_t vy_end = 0;
    int32_t vx_start = 0;
    int32_t vx_end = 0;
};

// Finds the exact half-open range [lo, hi) within [bound_lo, bound_hi) such that
// 0.0 <= origin + (i + 0.5) * inv_zoom < limit.
void compute_in_bounds_range(
    double origin,
    double zoom,
    double inv_zoom,
    int32_t limit,
    int32_t bound_lo,
    int32_t bound_hi,
    int32_t& out_lo,
    int32_t& out_hi
) noexcept {
    if (bound_lo >= bound_hi || limit <= 0) {
        out_lo = bound_lo;
        out_hi = bound_lo;
        return;
    }
    const double raw_lo = (-origin) * zoom - 0.5;
    const double raw_hi = (static_cast<double>(limit) - origin) * zoom - 0.5;
    const double d_lo = std::clamp(std::ceil(raw_lo), static_cast<double>(bound_lo), static_cast<double>(bound_hi));
    const double d_hi = std::clamp(std::ceil(raw_hi), static_cast<double>(bound_lo), static_cast<double>(bound_hi));
    int32_t lo = static_cast<int32_t>(d_lo);
    int32_t hi = static_cast<int32_t>(d_hi);
    const double flim = static_cast<double>(limit);

    while (lo > bound_lo) {
        const double c = origin + (static_cast<double>(lo - 1) + 0.5) * inv_zoom;
        if (c >= 0.0 && c < flim) {
            --lo;
        } else {
            break;
        }
    }
    while (lo < bound_hi) {
        const double c = origin + (static_cast<double>(lo) + 0.5) * inv_zoom;
        if (c < 0.0) {
            ++lo;
        } else {
            break;
        }
    }
    while (hi < bound_hi) {
        const double c = origin + (static_cast<double>(hi) + 0.5) * inv_zoom;
        if (c >= 0.0 && c < flim) {
            ++hi;
        } else {
            break;
        }
    }
    while (hi > lo) {
        const double c = origin + (static_cast<double>(hi - 1) + 0.5) * inv_zoom;
        if (c >= flim) {
            --hi;
        } else {
            break;
        }
    }
    if (lo > hi) {
        hi = lo;
    }
    out_lo = lo;
    out_hi = hi;
}

SamplingPlan make_sampling_plan(
    const DisplayPyramid& pyr,
    int32_t vw,
    int32_t vh,
    const ViewportSpec& vp
) {
    SamplingPlan plan{};
    plan.src_x = vp.src_x;
    plan.src_y = vp.src_y;
    plan.zoom = vp.zoom;
    plan.inv_zoom = 1.0 / vp.zoom;
    plan.bg_u32 = vp.bg_color.pack();
    plan.nearest = (vp.interp == InterpMode::Nearest) ||
                   (vp.interp == InterpMode::Auto && vp.zoom >= 2.0);
    if (pyr.empty()) {
        return plan;
    }
    const int32_t lvl_idx = pyr.select_level(vp.zoom);
    plan.lvl = &pyr.level(lvl_idx);
    plan.full_w = pyr.width();
    plan.full_h = pyr.height();
    plan.lw = plan.lvl->width;
    plan.lh = plan.lvl->height;
    plan.scale_x = static_cast<double>(plan.lw) / static_cast<double>(plan.full_w);
    plan.scale_y = static_cast<double>(plan.lh) / static_cast<double>(plan.full_h);
    compute_in_bounds_range(vp.src_y, vp.zoom, plan.inv_zoom, plan.full_h, 0, vh, plan.vy_start, plan.vy_end);
    compute_in_bounds_range(vp.src_x, vp.zoom, plan.inv_zoom, plan.full_w, 0, vw, plan.vx_start, plan.vx_end);
    return plan;
}

void render_row_segment(
    const SamplingPlan& plan,
    uint8_t* dst_row,
    int32_t vy,
    int32_t seg_x0,
    int32_t seg_x1
) noexcept {
    if (seg_x0 >= seg_x1) {
        return;
    }
    if (plan.lvl == nullptr || vy < plan.vy_start || vy >= plan.vy_end) {
        fill_u32_span(dst_row, seg_x0, seg_x1, plan.bg_u32);
        return;
    }

    const int32_t vx_start = std::max(seg_x0, plan.vx_start);
    const int32_t vx_end = std::min(seg_x1, plan.vx_end);
    if (vx_start >= vx_end) {
        fill_u32_span(dst_row, seg_x0, seg_x1, plan.bg_u32);
        return;
    }

    if (seg_x0 < vx_start) {
        fill_u32_span(dst_row, seg_x0, vx_start, plan.bg_u32);
    }
    if (vx_end < seg_x1) {
        fill_u32_span(dst_row, vx_end, seg_x1, plan.bg_u32);
    }

    const int32_t lw = plan.lw;
    const int32_t lh = plan.lh;
    const uint8_t* base = plan.lvl->bgra.data();
    const size_t row_bytes = static_cast<size_t>(lw) * 4u;
    const double ly_cont = (plan.src_y + (static_cast<double>(vy) + 0.5) * plan.inv_zoom) * plan.scale_y;
    const double step_lx = plan.inv_zoom * plan.scale_x;

    if (plan.nearest) {
        int32_t iy = static_cast<int32_t>(std::floor(ly_cont));
        iy = std::clamp(iy, 0, lh - 1);
        const uint8_t* src_row = base + static_cast<size_t>(iy) * row_bytes;
        const int32_t max_ix = lw - 1;
        const double lx0 = std::clamp(
            (plan.src_x + (static_cast<double>(vx_start) + 0.5) * plan.inv_zoom) * plan.scale_x,
            0.0,
            static_cast<double>(lw)
        );

        // Use 32.32 fixed-point when total span fits comfortably without int64 overflow.
        const int64_t seg_len = static_cast<int64_t>(vx_end - vx_start);
        if (step_lx * static_cast<double>(seg_len) < 1e8 && static_cast<double>(lw) < 1e8) {
            int64_t pos = static_cast<int64_t>(lx0 * kFp32Scale);
            const int64_t step = static_cast<int64_t>(step_lx * kFp32Scale);
            const int64_t last_pos = pos + step * (seg_len - 1);
            if (pos >= 0 && (last_pos >> 32) <= max_ix) {
                for (int32_t vx = vx_start; vx < vx_end; ++vx) {
                    const uint32_t ix = static_cast<uint32_t>(pos >> 32);
                    store_u32(
                        dst_row + static_cast<size_t>(vx) * 4u,
                        load_u32(src_row + static_cast<size_t>(ix) * 4u)
                    );
                    pos += step;
                }
            } else {
                for (int32_t vx = vx_start; vx < vx_end; ++vx) {
                    const int32_t ix = std::clamp(static_cast<int32_t>(pos >> 32), 0, max_ix);
                    store_u32(
                        dst_row + static_cast<size_t>(vx) * 4u,
                        load_u32(src_row + static_cast<size_t>(ix) * 4u)
                    );
                    pos += step;
                }
            }
        } else {
            for (int32_t vx = vx_start; vx < vx_end; ++vx) {
                const double lx = (plan.src_x + (static_cast<double>(vx) + 0.5) * plan.inv_zoom) * plan.scale_x;
                const int32_t ix = std::clamp(static_cast<int32_t>(std::floor(lx)), 0, max_ix);
                store_u32(
                    dst_row + static_cast<size_t>(vx) * 4u,
                    load_u32(src_row + static_cast<size_t>(ix) * 4u)
                );
            }
        }
        return;
    }

    // Bilinear sampling.
    const double fy = std::clamp(ly_cont - 0.5, 0.0, static_cast<double>(lh - 1));
    const int32_t y0 = static_cast<int32_t>(std::floor(fy));
    const int32_t y1 = std::min(y0 + 1, lh - 1);
    const uint32_t wy = (y0 == y1) ? 0u : static_cast<uint32_t>(std::lround((fy - static_cast<double>(y0)) * 256.0));
    const uint32_t iwy = 256u - wy;
    const uint8_t* row0 = base + static_cast<size_t>(y0) * row_bytes;
    const uint8_t* row1 = base + static_cast<size_t>(y1) * row_bytes;

    if (lw == 1) {
        const uint32_t p = (wy == 0u) ? load_u32(row0) : lerp_bgra_u8(load_u32(row0), load_u32(row1), wy, iwy);
        fill_u32_span(dst_row, vx_start, vx_end, p);
        return;
    }

    const double max_fx = static_cast<double>(lw - 1);
    const double fx_at_start = (plan.src_x + (static_cast<double>(vx_start) + 0.5) * plan.inv_zoom) * plan.scale_x - 0.5;

    // Partition [vx_start, vx_end) into left clamp (fx < 0), interior (0 <= fx < lw - 1), right clamp (fx >= lw - 1).
    int32_t vx_mid0 = vx_start;
    if (fx_at_start < 0.0) {
        const double needed = std::ceil((-fx_at_start) / step_lx);
        const double cand = std::clamp(static_cast<double>(vx_start) + needed,
                                       static_cast<double>(vx_start),
                                       static_cast<double>(vx_end));
        vx_mid0 = static_cast<int32_t>(cand);
        while (vx_mid0 > vx_start) {
            const double fx_prev = (plan.src_x + (static_cast<double>(vx_mid0 - 1) + 0.5) * plan.inv_zoom) * plan.scale_x - 0.5;
            if (fx_prev >= 0.0) {
                --vx_mid0;
            } else {
                break;
            }
        }
        while (vx_mid0 < vx_end) {
            const double fx_cur = (plan.src_x + (static_cast<double>(vx_mid0) + 0.5) * plan.inv_zoom) * plan.scale_x - 0.5;
            if (fx_cur < 0.0) {
                ++vx_mid0;
            } else {
                break;
            }
        }
        if (vx_mid0 > vx_start) {
            const uint32_t left_px = (wy == 0u) ? load_u32(row0)
                                                : lerp_bgra_u8(load_u32(row0), load_u32(row1), wy, iwy);
            fill_u32_span(dst_row, vx_start, vx_mid0, left_px);
        }
    }

    int32_t vx_mid1 = vx_end;
    if (vx_mid0 < vx_end) {
        const double fx_at_last = (plan.src_x + (static_cast<double>(vx_end - 1) + 0.5) * plan.inv_zoom) * plan.scale_x - 0.5;
        if (fx_at_last >= max_fx) {
            const double steps_to_max = std::ceil((max_fx - fx_at_start) / step_lx);
            const double cand = std::clamp(static_cast<double>(vx_start) + steps_to_max,
                                           static_cast<double>(vx_mid0),
                                           static_cast<double>(vx_end));
            vx_mid1 = static_cast<int32_t>(cand);
            while (vx_mid1 > vx_mid0) {
                const double fx_prev = (plan.src_x + (static_cast<double>(vx_mid1 - 1) + 0.5) * plan.inv_zoom) * plan.scale_x - 0.5;
                if (fx_prev >= max_fx) {
                    --vx_mid1;
                } else {
                    break;
                }
            }
            while (vx_mid1 < vx_end) {
                const double fx_cur = (plan.src_x + (static_cast<double>(vx_mid1) + 0.5) * plan.inv_zoom) * plan.scale_x - 0.5;
                if (fx_cur < max_fx) {
                    ++vx_mid1;
                } else {
                    break;
                }
            }
        }
    }

    if (vx_mid0 < vx_mid1) {
        const double fx0 = std::max(
            0.0,
            (plan.src_x + (static_cast<double>(vx_mid0) + 0.5) * plan.inv_zoom) * plan.scale_x - 0.5
        );
        const int64_t mid_len = static_cast<int64_t>(vx_mid1 - vx_mid0);
        const int32_t max_x0 = lw - 2;
        bool fp_safe = (step_lx * static_cast<double>(mid_len) < 1e8 && static_cast<double>(lw) < 1e8);
        int64_t pos = 0;
        int64_t step = 0;
        if (fp_safe) {
            pos = static_cast<int64_t>(fx0 * kFp32Scale);
            step = static_cast<int64_t>(step_lx * kFp32Scale);
            const int64_t last_pos = pos + step * (mid_len - 1);
            fp_safe = (pos >= 0 && step >= 0 && (last_pos >> 32) <= max_x0);
        }

        if (fp_safe) {
            const bool unit_step = (std::abs(step_lx - 1.0) <= 1e-12);
            if (unit_step) {
                const size_t base_off = static_cast<size_t>(pos >> 32) * 4u;
                const uint32_t wx = static_cast<uint32_t>(
                    ((static_cast<uint64_t>(pos) & 0xFFFFFFFFull) + 0x00800000ull) >> 24
                );
                const uint32_t iwx = 256u - wx;
                uint8_t* dst_p = dst_row + static_cast<size_t>(vx_mid0) * 4u;
                const uint8_t* r0p = row0 + base_off;
                const int32_t count = vx_mid1 - vx_mid0;

                if (wy == 0u && wx == 0u) {
                    std::memcpy(dst_p, r0p, static_cast<size_t>(count) * 4u);
                } else if (wy == 0u && wx == 256u) {
                    std::memcpy(dst_p, r0p + 4u, static_cast<size_t>(count) * 4u);
                } else if (wy == 0u) {
#if OPENFOCUS_CANVAS_SSE2
                    const __m128i zero = _mm_setzero_si128();
                    const __m128i wx_v = _mm_set1_epi16(static_cast<short>(wx));
                    const __m128i iwx_v = _mm_set1_epi16(static_cast<short>(iwx));
                    const __m128i round128 = _mm_set1_epi16(128);
                    int32_t i = 0;
                    for (; i + 2 <= count; i += 2) {
                        const size_t off = static_cast<size_t>(i) * 4u;
                        const __m128i a = _mm_unpacklo_epi8(
                            _mm_loadl_epi64(reinterpret_cast<const __m128i*>(r0p + off)), zero
                        );
                        const __m128i b = _mm_unpacklo_epi8(
                            _mm_loadl_epi64(reinterpret_cast<const __m128i*>(r0p + off + 4u)), zero
                        );
                        const __m128i out16 = _mm_srli_epi16(
                            _mm_add_epi16(_mm_add_epi16(_mm_mullo_epi16(a, iwx_v), _mm_mullo_epi16(b, wx_v)), round128),
                            8
                        );
                        _mm_storel_epi64(reinterpret_cast<__m128i*>(dst_p + off), _mm_packus_epi16(out16, zero));
                    }
                    for (; i < count; ++i) {
                        const size_t off = static_cast<size_t>(i) * 4u;
                        store_u32(dst_p + off, lerp_bgra_u8(load_u32(r0p + off), load_u32(r0p + off + 4u), wx, iwx));
                    }
#else
                    for (int32_t i = 0; i < count; ++i) {
                        const size_t off = static_cast<size_t>(i) * 4u;
                        store_u32(dst_p + off, lerp_bgra_u8(load_u32(r0p + off), load_u32(r0p + off + 4u), wx, iwx));
                    }
#endif
                } else {
                    const uint8_t* r1p = row1 + base_off;
#if OPENFOCUS_CANVAS_SSE2
                    const __m128i zero = _mm_setzero_si128();
                    const __m128i wy_v = _mm_set1_epi16(static_cast<short>(wy));
                    const __m128i iwy_v = _mm_set1_epi16(static_cast<short>(iwy));
                    const __m128i wx_v = _mm_set1_epi16(static_cast<short>(wx));
                    const __m128i iwx_v = _mm_set1_epi16(static_cast<short>(iwx));
                    const __m128i round128 = _mm_set1_epi16(128);
                    int32_t i = 0;
                    if (wx == 0u || wx == 256u) {
                        const size_t shift = (wx == 256u) ? 4u : 0u;
                        for (; i + 2 <= count; i += 2) {
                            const size_t off = static_cast<size_t>(i) * 4u;
                            const __m128i a = _mm_unpacklo_epi8(
                                _mm_loadl_epi64(reinterpret_cast<const __m128i*>(r0p + off + shift)), zero
                            );
                            const __m128i b = _mm_unpacklo_epi8(
                                _mm_loadl_epi64(reinterpret_cast<const __m128i*>(r1p + off + shift)), zero
                            );
                            const __m128i out16 = _mm_srli_epi16(
                                _mm_add_epi16(_mm_add_epi16(_mm_mullo_epi16(a, iwy_v), _mm_mullo_epi16(b, wy_v)), round128),
                                8
                            );
                            _mm_storel_epi64(reinterpret_cast<__m128i*>(dst_p + off), _mm_packus_epi16(out16, zero));
                        }
                        for (; i < count; ++i) {
                            const size_t off = static_cast<size_t>(i) * 4u;
                            store_u32(
                                dst_p + off,
                                lerp_bgra_u8(load_u32(r0p + off + shift), load_u32(r1p + off + shift), wy, iwy)
                            );
                        }
                    } else {
                        for (; i + 2 <= count; i += 2) {
                            const size_t off = static_cast<size_t>(i) * 4u;
                            // Load 3 pixels from r0 and r1: [p0, p1] and [p1, p2] -> blend vertically then horizontally.
                            const __m128i r0a = _mm_unpacklo_epi8(
                                _mm_loadl_epi64(reinterpret_cast<const __m128i*>(r0p + off)), zero
                            );
                            const __m128i r1a = _mm_unpacklo_epi8(
                                _mm_loadl_epi64(reinterpret_cast<const __m128i*>(r1p + off)), zero
                            );
                            const __m128i va = _mm_srli_epi16(
                                _mm_add_epi16(_mm_add_epi16(_mm_mullo_epi16(r0a, iwy_v), _mm_mullo_epi16(r1a, wy_v)), round128),
                                8
                            );
                            const __m128i r0b = _mm_unpacklo_epi8(
                                _mm_loadl_epi64(reinterpret_cast<const __m128i*>(r0p + off + 4u)), zero
                            );
                            const __m128i r1b = _mm_unpacklo_epi8(
                                _mm_loadl_epi64(reinterpret_cast<const __m128i*>(r1p + off + 4u)), zero
                            );
                            const __m128i vb = _mm_srli_epi16(
                                _mm_add_epi16(_mm_add_epi16(_mm_mullo_epi16(r0b, iwy_v), _mm_mullo_epi16(r1b, wy_v)), round128),
                                8
                            );
                            const __m128i out16 = _mm_srli_epi16(
                                _mm_add_epi16(_mm_add_epi16(_mm_mullo_epi16(va, iwx_v), _mm_mullo_epi16(vb, wx_v)), round128),
                                8
                            );
                            _mm_storel_epi64(reinterpret_cast<__m128i*>(dst_p + off), _mm_packus_epi16(out16, zero));
                        }
                        for (; i < count; ++i) {
                            const size_t off = static_cast<size_t>(i) * 4u;
                            store_u32(
                                dst_p + off,
                                bilerp_bgra_u8(
                                    load_u32(r0p + off), load_u32(r0p + off + 4u),
                                    load_u32(r1p + off), load_u32(r1p + off + 4u),
                                    wx, iwx, wy, iwy
                                )
                            );
                        }
                    }
#else
                    for (int32_t i = 0; i < count; ++i) {
                        const size_t off = static_cast<size_t>(i) * 4u;
                        store_u32(
                            dst_p + off,
                            bilerp_bgra_u8(
                                load_u32(r0p + off), load_u32(r0p + off + 4u),
                                load_u32(r1p + off), load_u32(r1p + off + 4u),
                                wx, iwx, wy, iwy
                            )
                        );
                    }
#endif
                }
            } else if (wy == 0u) {
#if OPENFOCUS_CANVAS_SSE2
                const __m128i zero = _mm_setzero_si128();
                const __m128i round128 = _mm_set1_epi16(128);
                for (int32_t vx = vx_mid0; vx < vx_mid1; ++vx) {
                    const size_t off = static_cast<size_t>(pos >> 32) * 4u;
                    const uint32_t wx = static_cast<uint32_t>(
                        ((static_cast<uint64_t>(pos) & 0xFFFFFFFFull) + 0x00800000ull) >> 24
                    );
                    const __m128i p01 = _mm_unpacklo_epi8(
                        _mm_loadl_epi64(reinterpret_cast<const __m128i*>(row0 + off)), zero
                    );
                    const __m128i p1 = _mm_srli_si128(p01, 8);
                    const __m128i wx_v = _mm_set1_epi16(static_cast<short>(wx));
                    const __m128i iwx_v = _mm_set1_epi16(static_cast<short>(256u - wx));
                    const __m128i out16 = _mm_srli_epi16(
                        _mm_add_epi16(_mm_add_epi16(_mm_mullo_epi16(p01, iwx_v), _mm_mullo_epi16(p1, wx_v)), round128),
                        8
                    );
                    const uint32_t px = static_cast<uint32_t>(_mm_cvtsi128_si32(_mm_packus_epi16(out16, zero)));
                    store_u32(dst_row + static_cast<size_t>(vx) * 4u, px);
                    pos += step;
                }
#else
                for (int32_t vx = vx_mid0; vx < vx_mid1; ++vx) {
                    const size_t off = static_cast<size_t>(pos >> 32) * 4u;
                    const uint32_t wx = static_cast<uint32_t>(
                        ((static_cast<uint64_t>(pos) & 0xFFFFFFFFull) + 0x00800000ull) >> 24
                    );
                    const uint32_t iwx = 256u - wx;
                    const uint32_t p00 = load_u32(row0 + off);
                    const uint32_t p01 = load_u32(row0 + off + 4u);
                    store_u32(dst_row + static_cast<size_t>(vx) * 4u, lerp_bgra_u8(p00, p01, wx, iwx));
                    pos += step;
                }
#endif
            } else {
#if OPENFOCUS_CANVAS_SSE2
                const __m128i zero = _mm_setzero_si128();
                const __m128i wy_v = _mm_set1_epi16(static_cast<short>(wy));
                const __m128i iwy_v = _mm_set1_epi16(static_cast<short>(iwy));
                const __m128i round128 = _mm_set1_epi16(128);
                for (int32_t vx = vx_mid0; vx < vx_mid1; ++vx) {
                    const size_t off = static_cast<size_t>(pos >> 32) * 4u;
                    const uint32_t wx = static_cast<uint32_t>(
                        ((static_cast<uint64_t>(pos) & 0xFFFFFFFFull) + 0x00800000ull) >> 24
                    );
                    const __m128i r0 = _mm_unpacklo_epi8(
                        _mm_loadl_epi64(reinterpret_cast<const __m128i*>(row0 + off)), zero
                    );
                    const __m128i r1 = _mm_unpacklo_epi8(
                        _mm_loadl_epi64(reinterpret_cast<const __m128i*>(row1 + off)), zero
                    );
                    const __m128i v = _mm_srli_epi16(
                        _mm_add_epi16(_mm_add_epi16(_mm_mullo_epi16(r0, iwy_v), _mm_mullo_epi16(r1, wy_v)), round128),
                        8
                    );
                    const __m128i v1 = _mm_srli_si128(v, 8);
                    const __m128i wx_v = _mm_set1_epi16(static_cast<short>(wx));
                    const __m128i iwx_v = _mm_set1_epi16(static_cast<short>(256u - wx));
                    const __m128i out16 = _mm_srli_epi16(
                        _mm_add_epi16(_mm_add_epi16(_mm_mullo_epi16(v, iwx_v), _mm_mullo_epi16(v1, wx_v)), round128),
                        8
                    );
                    const uint32_t px = static_cast<uint32_t>(_mm_cvtsi128_si32(_mm_packus_epi16(out16, zero)));
                    store_u32(dst_row + static_cast<size_t>(vx) * 4u, px);
                    pos += step;
                }
#else
                for (int32_t vx = vx_mid0; vx < vx_mid1; ++vx) {
                    const size_t off = static_cast<size_t>(pos >> 32) * 4u;
                    const uint32_t wx = static_cast<uint32_t>(
                        ((static_cast<uint64_t>(pos) & 0xFFFFFFFFull) + 0x00800000ull) >> 24
                    );
                    const uint32_t iwx = 256u - wx;
                    const uint32_t p00 = load_u32(row0 + off);
                    const uint32_t p01 = load_u32(row0 + off + 4u);
                    const uint32_t p10 = load_u32(row1 + off);
                    const uint32_t p11 = load_u32(row1 + off + 4u);
                    store_u32(
                        dst_row + static_cast<size_t>(vx) * 4u,
                        bilerp_bgra_u8(p00, p01, p10, p11, wx, iwx, wy, iwy)
                    );
                    pos += step;
                }
#endif
            }
        } else {
            for (int32_t vx = vx_mid0; vx < vx_mid1; ++vx) {
                const double fx = std::clamp(
                    (plan.src_x + (static_cast<double>(vx) + 0.5) * plan.inv_zoom) * plan.scale_x - 0.5,
                    0.0,
                    max_fx
                );
                const int32_t x0 = std::min(static_cast<int32_t>(std::floor(fx)), max_x0);
                const uint32_t wx = static_cast<uint32_t>(std::lround((fx - static_cast<double>(x0)) * 256.0));
                const uint32_t iwx = 256u - wx;
                const size_t off = static_cast<size_t>(x0) * 4u;
                const uint32_t p00 = load_u32(row0 + off);
                const uint32_t p01 = load_u32(row0 + off + 4u);
                if (wy == 0u) {
                    store_u32(dst_row + static_cast<size_t>(vx) * 4u, lerp_bgra_u8(p00, p01, wx, iwx));
                } else {
                    const uint32_t p10 = load_u32(row1 + off);
                    const uint32_t p11 = load_u32(row1 + off + 4u);
                    store_u32(
                        dst_row + static_cast<size_t>(vx) * 4u,
                        bilerp_bgra_u8(p00, p01, p10, p11, wx, iwx, wy, iwy)
                    );
                }
            }
        }
    }

    if (vx_mid1 < vx_end) {
        const size_t last_off = static_cast<size_t>(lw - 1) * 4u;
        const uint32_t right_px = (wy == 0u)
            ? load_u32(row0 + last_off)
            : lerp_bgra_u8(load_u32(row0 + last_off), load_u32(row1 + last_off), wy, iwy);
        fill_u32_span(dst_row, vx_mid1, vx_end, right_px);
    }
}

void validate_viewport_args(
    const uint8_t* out_bgra,
    int32_t vw,
    int32_t vh,
    int64_t out_stride_bytes,
    const ViewportSpec& vp
) {
    if (vw < 0 || vh < 0) {
        throw std::invalid_argument("Viewport dimensions must be non-negative");
    }
    if (vw > 0 && vh > 0 && out_bgra == nullptr) {
        throw std::invalid_argument("Viewport output buffer must not be null");
    }
    if (!(vp.zoom > 0.0) || !std::isfinite(vp.zoom) ||
        !std::isfinite(vp.src_x) || !std::isfinite(vp.src_y)) {
        throw std::invalid_argument("Viewport zoom must be finite > 0 and src_x/src_y must be finite");
    }
    if (out_stride_bytes != 0 && out_stride_bytes < static_cast<int64_t>(vw) * 4) {
        throw std::invalid_argument("Viewport output stride is smaller than vw * 4");
    }
}

inline float read_mask_value(
    const void* mask_data,
    MaskKind mask_kind,
    int64_t mask_row_stride_elems,
    int32_t x,
    int32_t y
) noexcept {
    const size_t idx = static_cast<size_t>(y) * static_cast<size_t>(mask_row_stride_elems) +
                       static_cast<size_t>(x);
    switch (mask_kind) {
        case MaskKind::None:
            return 1.0f;
        case MaskKind::Float32: {
            const float v = static_cast<const float*>(mask_data)[idx];
            return std::clamp(v, 0.0f, 1.0f);
        }
        case MaskKind::UInt8: {
            const uint8_t v = static_cast<const uint8_t*>(mask_data)[idx];
            return static_cast<float>(v) * (1.0f / 255.0f);
        }
        case MaskKind::Bool8: {
            return static_cast<const uint8_t*>(mask_data)[idx] != 0u ? 1.0f : 0.0f;
        }
    }
    return 1.0f;
}

template <typename SampleT>
DirtyRect composite_brush_dab_impl(
    SampleT* canvas,
    const SampleT* source,
    int32_t width,
    int32_t height,
    int32_t channels,
    int64_t canvas_row_stride_elems,
    int64_t source_row_stride_elems,
    double cx,
    double cy,
    double radius,
    double hardness,
    double opacity,
    const void* mask_data,
    MaskKind mask_kind,
    int64_t mask_row_stride_elems,
    int32_t offset_x,
    int32_t offset_y,
    int num_threads
) {
    if (canvas == nullptr || source == nullptr) {
        throw std::invalid_argument("Brush dab canvas and source pointers must not be null");
    }
    if (width <= 0 || height <= 0) {
        return DirtyRect{};
    }
    if (channels != 1 && channels != 3 && channels != 4) {
        throw std::invalid_argument("Brush dab supports 1, 3, or 4 channels");
    }
    const int64_t min_stride = static_cast<int64_t>(width) * static_cast<int64_t>(channels);
    if (canvas_row_stride_elems < min_stride || source_row_stride_elems < min_stride) {
        throw std::invalid_argument("Brush dab row stride is smaller than width * channels");
    }
    if (mask_kind != MaskKind::None) {
        if (mask_data == nullptr) {
            throw std::invalid_argument("Brush dab mask_data must not be null when mask_kind != None");
        }
        if (mask_row_stride_elems < width) {
            throw std::invalid_argument("Brush dab mask row stride is smaller than width");
        }
    }
    if (!std::isfinite(cx) || !std::isfinite(cy) || !std::isfinite(radius) ||
        !std::isfinite(hardness) || !std::isfinite(opacity)) {
        throw std::invalid_argument("Brush dab parameters must be finite");
    }
    const double op = std::clamp(opacity, 0.0, 1.0);
    if (radius <= 0.0 || op <= 0.0) {
        return DirtyRect{};
    }
    const double h = std::clamp(hardness, 0.0, 1.0);

    // Clamp bounding box to canvas and shifted source bounds.
    const double raw_x0 = std::floor(cx - radius);
    const double raw_y0 = std::floor(cy - radius);
    const double raw_x1 = std::ceil(cx + radius) + 1.0;
    const double raw_y1 = std::ceil(cy + radius) + 1.0;

    int32_t x0 = static_cast<int32_t>(std::clamp(raw_x0, 0.0, static_cast<double>(width)));
    int32_t y0 = static_cast<int32_t>(std::clamp(raw_y0, 0.0, static_cast<double>(height)));
    int32_t x1 = static_cast<int32_t>(std::clamp(raw_x1, 0.0, static_cast<double>(width)));
    int32_t y1 = static_cast<int32_t>(std::clamp(raw_y1, 0.0, static_cast<double>(height)));

    // Intersect with valid source coordinates sx = x + offset_x in [0, width), sy = y + offset_y in [0, height).
    const int64_t src_valid_x0 = -static_cast<int64_t>(offset_x);
    const int64_t src_valid_x1 = static_cast<int64_t>(width) - static_cast<int64_t>(offset_x);
    const int64_t src_valid_y0 = -static_cast<int64_t>(offset_y);
    const int64_t src_valid_y1 = static_cast<int64_t>(height) - static_cast<int64_t>(offset_y);

    x0 = static_cast<int32_t>(std::max<int64_t>(x0, src_valid_x0));
    x1 = static_cast<int32_t>(std::min<int64_t>(x1, src_valid_x1));
    y0 = static_cast<int32_t>(std::max<int64_t>(y0, src_valid_y0));
    y1 = static_cast<int32_t>(std::min<int64_t>(y1, src_valid_y1));

    if (x0 >= x1 || y0 >= y1) {
        return DirtyRect{};
    }

    const double r_sq = radius * radius;
    const float inv_radius_f = static_cast<float>(1.0 / radius);
    const bool hard_brush = (h >= 1.0 - 1e-12);
    const float h_f = static_cast<float>(h);
    const float inv_soft_lut_scale = hard_brush ? 0.0f : (static_cast<float>(kCosLutSize) / static_cast<float>(1.0 - h));
    const float* cos_lut = cosine_falloff_lut().data();
    const float op_f = static_cast<float>(op);
    const float max_sample = static_cast<float>(std::numeric_limits<SampleT>::max());

    auto process_band = [&](int32_t ry_start, int32_t ry_stop) -> DirtyRect {
        int32_t min_x = std::numeric_limits<int32_t>::max();
        int32_t min_y = std::numeric_limits<int32_t>::max();
        int32_t max_x = -1;
        int32_t max_y = -1;

        for (int32_t y = ry_start; y < ry_stop; ++y) {
            const double dy = static_cast<double>(y) - cy;
            const double dy2 = dy * dy;
            if (dy2 > r_sq) {
                continue;
            }
            const double dx_lim = std::sqrt(std::max(0.0, r_sq - dy2));
            const int32_t rx0 = std::max(x0, static_cast<int32_t>(std::floor(cx - dx_lim)));
            const int32_t rx1 = std::min(x1, static_cast<int32_t>(std::ceil(cx + dx_lim)) + 1);
            if (rx0 >= rx1) {
                continue;
            }

            SampleT* dst_row = canvas + static_cast<size_t>(y) * static_cast<size_t>(canvas_row_stride_elems);
            const SampleT* src_row = source +
                                     static_cast<size_t>(y + offset_y) * static_cast<size_t>(source_row_stride_elems);

            int32_t row_min_x = std::numeric_limits<int32_t>::max();
            int32_t row_max_x = -1;

            for (int32_t x = rx0; x < rx1; ++x) {
                const double dx = static_cast<double>(x) - cx;
                const double dist2 = dx * dx + dy2;
                if (dist2 > r_sq) {
                    continue;
                }
                float falloff = 1.0f;
                if (!hard_brush) {
                    const float r_norm = std::sqrt(static_cast<float>(dist2)) * inv_radius_f;
                    if (r_norm > h_f) {
                        const float fidx = std::clamp(
                            (r_norm - h_f) * inv_soft_lut_scale,
                            0.0f,
                            static_cast<float>(kCosLutSize)
                        );
                        const int32_t idx = std::min(static_cast<int32_t>(fidx), kCosLutSize - 1);
                        const float frac = fidx - static_cast<float>(idx);
                        falloff = cos_lut[idx] + frac * (cos_lut[idx + 1] - cos_lut[idx]);
                    }
                }
                float alpha = falloff * op_f;
                if (mask_kind != MaskKind::None) {
                    alpha *= read_mask_value(mask_data, mask_kind, mask_row_stride_elems, x, y);
                }
                if (alpha <= 0.0f) {
                    continue;
                }

                SampleT* dp = dst_row + static_cast<size_t>(x) * static_cast<size_t>(channels);
                const SampleT* sp = src_row + static_cast<size_t>(x + offset_x) * static_cast<size_t>(channels);

                if (alpha >= 1.0f) {
                    for (int32_t c = 0; c < channels; ++c) {
                        dp[c] = sp[c];
                    }
                } else {
                    for (int32_t c = 0; c < channels; ++c) {
                        const float dv = static_cast<float>(dp[c]);
                        const float sv = static_cast<float>(sp[c]);
                        const float blended = std::clamp(dv + alpha * (sv - dv), 0.0f, max_sample);
                        dp[c] = static_cast<SampleT>(blended + 0.5f);
                    }
                }

                if (x < row_min_x) {
                    row_min_x = x;
                }
                row_max_x = x;
            }

            if (row_max_x >= 0) {
                if (row_min_x < min_x) {
                    min_x = row_min_x;
                }
                if (row_max_x > max_x) {
                    max_x = row_max_x;
                }
                if (y < min_y) {
                    min_y = y;
                }
                max_y = y;
            }
        }

        if (max_x < 0 || max_y < 0) {
            return DirtyRect{};
        }
        return DirtyRect{min_x, min_y, max_x + 1, max_y + 1};
    };

    const int32_t bh = y1 - y0;
    const int64_t box_pixels = static_cast<int64_t>(x1 - x0) * static_cast<int64_t>(bh);
    if (box_pixels >= kParallelPixelThreshold && bh >= 64) {
        const int64_t band = std::max<int64_t>(16, bh / 16);
        const int64_t num_tasks = (bh + band - 1) / band;
        std::vector<DirtyRect> partials(static_cast<size_t>(num_tasks));
        openfocus::parallel_for(bh, band, num_threads, [&](int64_t start, int64_t stop) {
            const size_t tid = static_cast<size_t>(start / band);
            partials[tid] = process_band(y0 + static_cast<int32_t>(start), y0 + static_cast<int32_t>(stop));
        });
        int32_t min_x = std::numeric_limits<int32_t>::max();
        int32_t min_y = std::numeric_limits<int32_t>::max();
        int32_t max_x = -1;
        int32_t max_y = -1;
        for (const auto& p : partials) {
            if (!p.empty()) {
                min_x = std::min(min_x, p.x0);
                min_y = std::min(min_y, p.y0);
                max_x = std::max(max_x, p.x1);
                max_y = std::max(max_y, p.y1);
            }
        }
        if (max_x < 0 || max_y < 0) {
            return DirtyRect{};
        }
        return DirtyRect{min_x, min_y, max_x, max_y};
    }

    return process_band(y0, y1);
}

}  // namespace

int32_t pixel_format_channels(PixelFormat format) noexcept {
    switch (format) {
        case PixelFormat::RGB:
        case PixelFormat::BGR:
            return 3;
        case PixelFormat::RGBA:
        case PixelFormat::BGRA:
            return 4;
        case PixelFormat::GRAY:
            return 1;
    }
    return 3;
}

void DisplayPyramid::allocate_levels(int32_t width, int32_t height, int32_t min_dim) {
    levels_.clear();
    min_dim_ = min_dim;
    int32_t w = width;
    int32_t h = height;
    for (;;) {
        PyramidLevel lvl;
        lvl.width = w;
        lvl.height = h;
        lvl.bgra.allocate(static_cast<size_t>(w) * static_cast<size_t>(h) * 4u);
        levels_.push_back(std::move(lvl));
        if (std::min(w, h) <= min_dim || (w <= 1 && h <= 1)) {
            break;
        }
        w = (w + 1) >> 1;
        h = (h + 1) >> 1;
    }
}

void DisplayPyramid::downsample_region(int32_t src_level, DirtyRect src_rect, int num_threads) {
    const PyramidLevel& src = levels_[static_cast<size_t>(src_level)];
    PyramidLevel& dst = levels_[static_cast<size_t>(src_level + 1)];

    const int32_t sw = src.width;
    const int32_t sh = src.height;
    const int32_t dw = dst.width;
    const int32_t dh = dst.height;

    const int32_t dx0 = std::clamp(src_rect.x0 >> 1, 0, dw);
    const int32_t dy0 = std::clamp(src_rect.y0 >> 1, 0, dh);
    const int32_t dx1 = std::clamp((src_rect.x1 + 1) >> 1, 0, dw);
    const int32_t dy1 = std::clamp((src_rect.y1 + 1) >> 1, 0, dh);
    if (dx0 >= dx1 || dy0 >= dy1) {
        return;
    }

    const size_t src_stride = static_cast<size_t>(sw) * 4u;
    const size_t dst_stride = static_cast<size_t>(dw) * 4u;
    const uint8_t* src_base = src.bgra.data();
    uint8_t* dst_base = dst.bgra.data();

    const int32_t pair_x_end = std::min(dx1, sw >> 1);
    const bool has_odd_x = (dx1 > pair_x_end);
    const int32_t rh = dy1 - dy0;

    auto ds_rows = [&](int64_t r_start, int64_t r_stop) {
#if OPENFOCUS_CANVAS_SSE2
        const __m128i zero = _mm_setzero_si128();
        const __m128i round2 = _mm_set1_epi16(2);
#endif
        for (int64_t r = r_start; r < r_stop; ++r) {
            const int32_t dy = dy0 + static_cast<int32_t>(r);
            const int32_t sy0 = dy * 2;
            const bool has_row1 = (sy0 + 1 < sh);
            const uint8_t* srow0 = src_base + static_cast<size_t>(sy0) * src_stride;
            uint8_t* drow = dst_base + static_cast<size_t>(dy) * dst_stride;

            if (has_row1) {
                const uint8_t* srow1 = srow0 + src_stride;
                int32_t dx = dx0;
#if OPENFOCUS_CANVAS_SSE2
                for (; dx + 2 <= pair_x_end; dx += 2) {
                    const size_t soff = static_cast<size_t>(dx) * 8u;
                    const __m128i r0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(srow0 + soff));
                    const __m128i r1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(srow1 + soff));
                    const __m128i lo_sum = _mm_add_epi16(_mm_unpacklo_epi8(r0, zero), _mm_unpacklo_epi8(r1, zero));
                    const __m128i hi_sum = _mm_add_epi16(_mm_unpackhi_epi8(r0, zero), _mm_unpackhi_epi8(r1, zero));
                    const __m128i p0 = _mm_add_epi16(lo_sum, _mm_srli_si128(lo_sum, 8));
                    const __m128i p1 = _mm_add_epi16(hi_sum, _mm_srli_si128(hi_sum, 8));
                    const __m128i both = _mm_unpacklo_epi64(p0, p1);
                    const __m128i avg = _mm_srli_epi16(_mm_add_epi16(both, round2), 2);
                    _mm_storel_epi64(
                        reinterpret_cast<__m128i*>(drow + static_cast<size_t>(dx) * 4u),
                        _mm_packus_epi16(avg, zero)
                    );
                }
#endif
                for (; dx < pair_x_end; ++dx) {
                    const size_t soff = static_cast<size_t>(dx) * 8u;
                    const uint32_t p00 = load_u32(srow0 + soff);
                    const uint32_t p01 = load_u32(srow0 + soff + 4u);
                    const uint32_t p10 = load_u32(srow1 + soff);
                    const uint32_t p11 = load_u32(srow1 + soff + 4u);
                    store_u32(drow + static_cast<size_t>(dx) * 4u, avg4_bgra(p00, p01, p10, p11));
                }
                if (has_odd_x) {
                    const int32_t odd_dx = pair_x_end;
                    const size_t soff = static_cast<size_t>(odd_dx) * 8u;
                    const uint32_t p00 = load_u32(srow0 + soff);
                    const uint32_t p10 = load_u32(srow1 + soff);
                    store_u32(drow + static_cast<size_t>(odd_dx) * 4u, avg2_bgra(p00, p10));
                }
            } else {
                for (int32_t dx = dx0; dx < pair_x_end; ++dx) {
                    const size_t soff = static_cast<size_t>(dx) * 8u;
                    const uint32_t p00 = load_u32(srow0 + soff);
                    const uint32_t p01 = load_u32(srow0 + soff + 4u);
                    store_u32(drow + static_cast<size_t>(dx) * 4u, avg2_bgra(p00, p01));
                }
                if (has_odd_x) {
                    const int32_t odd_dx = pair_x_end;
                    const size_t soff = static_cast<size_t>(odd_dx) * 8u;
                    store_u32(drow + static_cast<size_t>(odd_dx) * 4u, load_u32(srow0 + soff));
                }
            }
        }
    };

    const int64_t pixels = static_cast<int64_t>(dx1 - dx0) * static_cast<int64_t>(rh);
    if (pixels >= kParallelPixelThreshold && rh >= 32) {
        const int64_t band = compute_band_size(rh, num_threads);
        openfocus::parallel_for(rh, band, num_threads, ds_rows);
    } else {
        ds_rows(0, rh);
    }
}

DisplayPyramid DisplayPyramid::build_u8(
    const uint8_t* src,
    int32_t width,
    int32_t height,
    int64_t row_stride_bytes,
    PixelFormat format,
    int32_t min_dim,
    int num_threads
) {
    const int32_t channels = pixel_format_channels(format);
    validate_build_args(src, width, height, row_stride_bytes, channels, min_dim);

    DisplayPyramid pyr;
    pyr.allocate_levels(width, height, min_dim);
    convert_rect_u8_to_bgra(
        src,
        row_stride_bytes,
        format,
        pyr.levels_[0].bgra.data(),
        width,
        DirtyRect{0, 0, width, height},
        num_threads
    );
    for (int32_t lvl = 0; lvl + 1 < pyr.num_levels(); ++lvl) {
        const auto& cur = pyr.levels_[static_cast<size_t>(lvl)];
        pyr.downsample_region(lvl, DirtyRect{0, 0, cur.width, cur.height}, num_threads);
    }
    return pyr;
}

DisplayPyramid DisplayPyramid::build_u16(
    const uint16_t* src,
    int32_t width,
    int32_t height,
    int64_t row_stride_elems,
    PixelFormat format,
    int32_t min_dim,
    int num_threads
) {
    const int32_t channels = pixel_format_channels(format);
    validate_build_args(src, width, height, row_stride_elems, channels, min_dim);

    DisplayPyramid pyr;
    pyr.allocate_levels(width, height, min_dim);
    convert_rect_u16_to_bgra(
        src,
        row_stride_elems,
        format,
        pyr.levels_[0].bgra.data(),
        width,
        DirtyRect{0, 0, width, height},
        num_threads
    );
    for (int32_t lvl = 0; lvl + 1 < pyr.num_levels(); ++lvl) {
        const auto& cur = pyr.levels_[static_cast<size_t>(lvl)];
        pyr.downsample_region(lvl, DirtyRect{0, 0, cur.width, cur.height}, num_threads);
    }
    return pyr;
}

size_t DisplayPyramid::memory_bytes() const noexcept {
    size_t total = 0;
    for (const auto& lvl : levels_) {
        total += lvl.bgra.size();
    }
    return total;
}

const PyramidLevel& DisplayPyramid::level(int32_t index) const {
    if (index < 0 || index >= num_levels()) {
        throw std::out_of_range("DisplayPyramid level index out of range");
    }
    return levels_[static_cast<size_t>(index)];
}

PyramidLevel& DisplayPyramid::level_mut(int32_t index) {
    if (index < 0 || index >= num_levels()) {
        throw std::out_of_range("DisplayPyramid level index out of range");
    }
    return levels_[static_cast<size_t>(index)];
}

int32_t DisplayPyramid::select_level(double zoom) const noexcept {
    if (levels_.size() <= 1 || !(zoom > 0.0) || zoom >= 1.0) {
        return 0;
    }
    const double inv_zoom = 1.0 / zoom;
    const int32_t max_lvl = static_cast<int32_t>(levels_.size()) - 1;
    const double raw = std::floor(std::log2(inv_zoom));
    if (raw <= 0.0) {
        return 0;
    }
    if (raw >= static_cast<double>(max_lvl)) {
        return max_lvl;
    }
    return static_cast<int32_t>(raw);
}

void render_viewport_bgra(
    const DisplayPyramid& pyr,
    uint8_t* out_bgra,
    int32_t vw,
    int32_t vh,
    int64_t out_stride_bytes,
    const ViewportSpec& vp,
    int num_threads
) {
    validate_viewport_args(out_bgra, vw, vh, out_stride_bytes, vp);
    if (vw == 0 || vh == 0) {
        return;
    }
    const size_t dst_stride = (out_stride_bytes == 0)
        ? (static_cast<size_t>(vw) * 4u)
        : static_cast<size_t>(out_stride_bytes);
    const SamplingPlan plan = make_sampling_plan(pyr, vw, vh, vp);

    auto render_rows = [&](int64_t r_start, int64_t r_stop) {
        for (int64_t r = r_start; r < r_stop; ++r) {
            const int32_t vy = static_cast<int32_t>(r);
            uint8_t* dst_row = out_bgra + static_cast<size_t>(vy) * dst_stride;
            render_row_segment(plan, dst_row, vy, 0, vw);
        }
    };

    const int64_t pixels = static_cast<int64_t>(vw) * static_cast<int64_t>(vh);
    if (pixels >= kParallelPixelThreshold && vh >= 32) {
        const int64_t band = compute_band_size(vh, num_threads);
        openfocus::parallel_for(vh, band, num_threads, render_rows);
    } else {
        render_rows(0, vh);
    }
}

void render_wipe_viewport_bgra(
    const DisplayPyramid& pyr_a,
    const DisplayPyramid& pyr_b,
    uint8_t* out_bgra,
    int32_t vw,
    int32_t vh,
    int64_t out_stride_bytes,
    const ViewportSpec& vp,
    const WipeSpec& wipe,
    int num_threads
) {
    validate_viewport_args(out_bgra, vw, vh, out_stride_bytes, vp);
    if (!std::isfinite(wipe.split_pos)) {
        throw std::invalid_argument("Wipe split_pos must be finite");
    }
    if (vw == 0 || vh == 0) {
        return;
    }
    if (wipe.peek == WipePeekSide::ShowA) {
        render_viewport_bgra(pyr_a, out_bgra, vw, vh, out_stride_bytes, vp, num_threads);
        return;
    }
    if (wipe.peek == WipePeekSide::ShowB) {
        render_viewport_bgra(pyr_b, out_bgra, vw, vh, out_stride_bytes, vp, num_threads);
        return;
    }

    const size_t dst_stride = (out_stride_bytes == 0)
        ? (static_cast<size_t>(vw) * 4u)
        : static_cast<size_t>(out_stride_bytes);
    const SamplingPlan plan_a = make_sampling_plan(pyr_a, vw, vh, vp);
    const SamplingPlan plan_b = make_sampling_plan(pyr_b, vw, vh, vp);

    const double clamped_split = std::clamp(wipe.split_pos, 0.0, 1.0);
    const int32_t thickness = std::max<int32_t>(0, wipe.divider_thickness);
    const uint32_t div_u32 = wipe.divider_color.pack();

    if (wipe.orientation == WipeOrientation::Vertical) {
        const int32_t split_x = std::clamp(static_cast<int32_t>(std::lround(clamped_split * vw)), 0, vw);
        const int32_t div_start = (thickness > 0)
            ? std::clamp(split_x - thickness / 2, 0, vw)
            : split_x;
        const int32_t div_end = (thickness > 0)
            ? std::clamp(div_start + thickness, 0, vw)
            : split_x;
        const int32_t left_end = std::min(split_x, div_start);
        const int32_t right_start = std::max(split_x, div_end);

        auto render_rows = [&](int64_t r_start, int64_t r_stop) {
            for (int64_t r = r_start; r < r_stop; ++r) {
                const int32_t vy = static_cast<int32_t>(r);
                uint8_t* dst_row = out_bgra + static_cast<size_t>(vy) * dst_stride;
                if (left_end > 0) {
                    render_row_segment(plan_a, dst_row, vy, 0, left_end);
                }
                if (div_end > div_start) {
                    fill_u32_span(dst_row, div_start, div_end, div_u32);
                }
                if (right_start < vw) {
                    render_row_segment(plan_b, dst_row, vy, right_start, vw);
                }
            }
        };

        const int64_t pixels = static_cast<int64_t>(vw) * static_cast<int64_t>(vh);
        if (pixels >= kParallelPixelThreshold && vh >= 32) {
            const int64_t band = compute_band_size(vh, num_threads);
            openfocus::parallel_for(vh, band, num_threads, render_rows);
        } else {
            render_rows(0, vh);
        }
    } else {
        const int32_t split_y = std::clamp(static_cast<int32_t>(std::lround(clamped_split * vh)), 0, vh);
        const int32_t div_start = (thickness > 0)
            ? std::clamp(split_y - thickness / 2, 0, vh)
            : split_y;
        const int32_t div_end = (thickness > 0)
            ? std::clamp(div_start + thickness, 0, vh)
            : split_y;

        auto render_rows = [&](int64_t r_start, int64_t r_stop) {
            for (int64_t r = r_start; r < r_stop; ++r) {
                const int32_t vy = static_cast<int32_t>(r);
                uint8_t* dst_row = out_bgra + static_cast<size_t>(vy) * dst_stride;
                if (vy >= div_start && vy < div_end) {
                    fill_u32_span(dst_row, 0, vw, div_u32);
                } else if (vy < split_y) {
                    render_row_segment(plan_a, dst_row, vy, 0, vw);
                } else {
                    render_row_segment(plan_b, dst_row, vy, 0, vw);
                }
            }
        };

        const int64_t pixels = static_cast<int64_t>(vw) * static_cast<int64_t>(vh);
        if (pixels >= kParallelPixelThreshold && vh >= 32) {
            const int64_t band = compute_band_size(vh, num_threads);
            openfocus::parallel_for(vh, band, num_threads, render_rows);
        } else {
            render_rows(0, vh);
        }
    }
}

DirtyRect update_dirty_rect_u8(
    DisplayPyramid& pyr,
    const uint8_t* src,
    int32_t width,
    int32_t height,
    int64_t row_stride_bytes,
    PixelFormat format,
    DirtyRect rect,
    int num_threads
) {
    if (pyr.empty()) {
        throw std::invalid_argument("Cannot update dirty rect on an empty DisplayPyramid");
    }
    if (width != pyr.width() || height != pyr.height()) {
        throw std::invalid_argument("Dirty rect source dimensions must match DisplayPyramid dimensions");
    }
    const int32_t channels = pixel_format_channels(format);
    validate_build_args(src, width, height, row_stride_bytes, channels, pyr.min_dim());

    DirtyRect clamped{
        std::clamp(rect.x0, 0, width),
        std::clamp(rect.y0, 0, height),
        std::clamp(rect.x1, 0, width),
        std::clamp(rect.y1, 0, height),
    };
    if (clamped.empty()) {
        return DirtyRect{};
    }

    convert_rect_u8_to_bgra(
        src,
        row_stride_bytes,
        format,
        pyr.levels_[0].bgra.data(),
        width,
        clamped,
        num_threads
    );

    DirtyRect cur = clamped;
    for (int32_t lvl = 0; lvl + 1 < pyr.num_levels(); ++lvl) {
        pyr.downsample_region(lvl, cur, num_threads);
        const auto& next = pyr.levels_[static_cast<size_t>(lvl + 1)];
        cur = DirtyRect{
            std::clamp(cur.x0 >> 1, 0, next.width),
            std::clamp(cur.y0 >> 1, 0, next.height),
            std::clamp((cur.x1 + 1) >> 1, 0, next.width),
            std::clamp((cur.y1 + 1) >> 1, 0, next.height),
        };
        if (cur.empty()) {
            break;
        }
    }
    return clamped;
}

DirtyRect update_dirty_rect_u16(
    DisplayPyramid& pyr,
    const uint16_t* src,
    int32_t width,
    int32_t height,
    int64_t row_stride_elems,
    PixelFormat format,
    DirtyRect rect,
    int num_threads
) {
    if (pyr.empty()) {
        throw std::invalid_argument("Cannot update dirty rect on an empty DisplayPyramid");
    }
    if (width != pyr.width() || height != pyr.height()) {
        throw std::invalid_argument("Dirty rect source dimensions must match DisplayPyramid dimensions");
    }
    const int32_t channels = pixel_format_channels(format);
    validate_build_args(src, width, height, row_stride_elems, channels, pyr.min_dim());

    DirtyRect clamped{
        std::clamp(rect.x0, 0, width),
        std::clamp(rect.y0, 0, height),
        std::clamp(rect.x1, 0, width),
        std::clamp(rect.y1, 0, height),
    };
    if (clamped.empty()) {
        return DirtyRect{};
    }

    convert_rect_u16_to_bgra(
        src,
        row_stride_elems,
        format,
        pyr.levels_[0].bgra.data(),
        width,
        clamped,
        num_threads
    );

    DirtyRect cur = clamped;
    for (int32_t lvl = 0; lvl + 1 < pyr.num_levels(); ++lvl) {
        pyr.downsample_region(lvl, cur, num_threads);
        const auto& next = pyr.levels_[static_cast<size_t>(lvl + 1)];
        cur = DirtyRect{
            std::clamp(cur.x0 >> 1, 0, next.width),
            std::clamp(cur.y0 >> 1, 0, next.height),
            std::clamp((cur.x1 + 1) >> 1, 0, next.width),
            std::clamp((cur.y1 + 1) >> 1, 0, next.height),
        };
        if (cur.empty()) {
            break;
        }
    }
    return clamped;
}

DirtyRect composite_brush_dab_u8(
    uint8_t* canvas,
    const uint8_t* source,
    int32_t width,
    int32_t height,
    int32_t channels,
    int64_t canvas_row_stride_elems,
    int64_t source_row_stride_elems,
    double cx,
    double cy,
    double radius,
    double hardness,
    double opacity,
    const void* mask_data,
    MaskKind mask_kind,
    int64_t mask_row_stride_elems,
    int32_t offset_x,
    int32_t offset_y,
    int num_threads
) {
    return composite_brush_dab_impl<uint8_t>(
        canvas,
        source,
        width,
        height,
        channels,
        canvas_row_stride_elems,
        source_row_stride_elems,
        cx,
        cy,
        radius,
        hardness,
        opacity,
        mask_data,
        mask_kind,
        mask_row_stride_elems,
        offset_x,
        offset_y,
        num_threads
    );
}

DirtyRect composite_brush_dab_u16(
    uint16_t* canvas,
    const uint16_t* source,
    int32_t width,
    int32_t height,
    int32_t channels,
    int64_t canvas_row_stride_elems,
    int64_t source_row_stride_elems,
    double cx,
    double cy,
    double radius,
    double hardness,
    double opacity,
    const void* mask_data,
    MaskKind mask_kind,
    int64_t mask_row_stride_elems,
    int32_t offset_x,
    int32_t offset_y,
    int num_threads
) {
    return composite_brush_dab_impl<uint16_t>(
        canvas,
        source,
        width,
        height,
        channels,
        canvas_row_stride_elems,
        source_row_stride_elems,
        cx,
        cy,
        radius,
        hardness,
        opacity,
        mask_data,
        mask_kind,
        mask_row_stride_elems,
        offset_x,
        offset_y,
        num_threads
    );
}

}  // namespace canvas
}  // namespace openfocus
