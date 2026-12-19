// Native C++17 I/O & decode hot-path kernels (zero external library deps).
// Provides fused TIFF/Linear-DNG post-processing (byteswap + predictor=2
// horizontal undifferencing + RGB->BGR swap), PackBits RLE decoding, and
// zero-temp-plane Bayer / X-Trans RAW proxy generation.

#include "io_kernels.hpp"
#include "thread_pool.hpp"

#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <utility>

#pragma STDC FP_CONTRACT OFF

namespace nb = nanobind;

namespace openfocus::io {
namespace {

inline std::uint16_t bswap16(std::uint16_t v) noexcept {
    return static_cast<std::uint16_t>((v >> 8) | (v << 8));
}

inline float clamp01(float v) noexcept {
    return v < 0.0f ? 0.0f : (v > 1.0f ? 1.0f : v);
}

inline int round_u16_idx(float v) noexcept {
    float scaled = clamp01(v) * 65535.0f;
    int idx = static_cast<int>(std::rintf(scaled));
    return idx < 0 ? 0 : (idx > 65535 ? 65535 : idx);
}

void tiff_postprocess_u8_band(std::uint8_t* data, int64_t width, int64_t channels,
                              int64_t y0, int64_t y1, bool unpredict, bool swap_rb) noexcept {
    const int64_t row_elems = width * channels;
    if (unpredict) {
        if (channels == 1) {
            for (int64_t y = y0; y < y1; ++y) {
                std::uint8_t* row = data + y * row_elems;
                std::uint8_t acc = 0;
                for (int64_t x = 0; x < width; ++x) {
                    acc = static_cast<std::uint8_t>(acc + row[x]);
                    row[x] = acc;
                }
            }
        } else if (channels == 3) {
            for (int64_t y = y0; y < y1; ++y) {
                std::uint8_t* row = data + y * row_elems;
                std::uint8_t a0 = 0, a1 = 0, a2 = 0;
                if (swap_rb) {
                    for (int64_t x = 0; x < width; ++x) {
                        std::uint8_t* p = row + x * 3;
                        a0 = static_cast<std::uint8_t>(a0 + p[0]);
                        a1 = static_cast<std::uint8_t>(a1 + p[1]);
                        a2 = static_cast<std::uint8_t>(a2 + p[2]);
                        p[0] = a2;
                        p[1] = a1;
                        p[2] = a0;
                    }
                } else {
                    for (int64_t x = 0; x < width; ++x) {
                        std::uint8_t* p = row + x * 3;
                        a0 = static_cast<std::uint8_t>(a0 + p[0]);
                        a1 = static_cast<std::uint8_t>(a1 + p[1]);
                        a2 = static_cast<std::uint8_t>(a2 + p[2]);
                        p[0] = a0;
                        p[1] = a1;
                        p[2] = a2;
                    }
                }
            }
        } else {
            const int64_t ch = std::min<int64_t>(channels, 4);
            for (int64_t y = y0; y < y1; ++y) {
                std::uint8_t* row = data + y * row_elems;
                std::uint8_t acc[4] = {0, 0, 0, 0};
                for (int64_t x = 0; x < width; ++x) {
                    std::uint8_t* p = row + x * channels;
                    for (int64_t c = 0; c < ch; ++c) {
                        acc[c] = static_cast<std::uint8_t>(acc[c] + p[c]);
                        p[c] = acc[c];
                    }
                    if (swap_rb && ch >= 3) {
                        std::swap(p[0], p[2]);
                    }
                }
            }
        }
        return;
    }
    if (swap_rb && channels >= 3) {
        for (int64_t y = y0; y < y1; ++y) {
            std::uint8_t* row = data + y * row_elems;
            for (int64_t x = 0; x < width; ++x) {
                std::uint8_t* p = row + x * channels;
                std::swap(p[0], p[2]);
            }
        }
    }
}

void tiff_postprocess_u16_band(std::uint16_t* data, int64_t width, int64_t channels,
                               int64_t y0, int64_t y1, bool byteswap,
                               bool unpredict, bool swap_rb) noexcept {
    const int64_t row_elems = width * channels;
    if (unpredict) {
        if (channels == 1) {
            for (int64_t y = y0; y < y1; ++y) {
                std::uint16_t* row = data + y * row_elems;
                std::uint16_t acc = 0;
                for (int64_t x = 0; x < width; ++x) {
                    const std::uint16_t v = byteswap ? bswap16(row[x]) : row[x];
                    acc = static_cast<std::uint16_t>(acc + v);
                    row[x] = acc;
                }
            }
        } else if (channels == 3) {
            for (int64_t y = y0; y < y1; ++y) {
                std::uint16_t* row = data + y * row_elems;
                std::uint16_t a0 = 0, a1 = 0, a2 = 0;
                for (int64_t x = 0; x < width; ++x) {
                    std::uint16_t* p = row + x * 3;
                    const std::uint16_t v0 = byteswap ? bswap16(p[0]) : p[0];
                    const std::uint16_t v1 = byteswap ? bswap16(p[1]) : p[1];
                    const std::uint16_t v2 = byteswap ? bswap16(p[2]) : p[2];
                    a0 = static_cast<std::uint16_t>(a0 + v0);
                    a1 = static_cast<std::uint16_t>(a1 + v1);
                    a2 = static_cast<std::uint16_t>(a2 + v2);
                    if (swap_rb) {
                        p[0] = a2;
                        p[1] = a1;
                        p[2] = a0;
                    } else {
                        p[0] = a0;
                        p[1] = a1;
                        p[2] = a2;
                    }
                }
            }
        } else {
            const int64_t ch = std::min<int64_t>(channels, 4);
            for (int64_t y = y0; y < y1; ++y) {
                std::uint16_t* row = data + y * row_elems;
                std::uint16_t acc[4] = {0, 0, 0, 0};
                for (int64_t x = 0; x < width; ++x) {
                    std::uint16_t* p = row + x * channels;
                    for (int64_t c = 0; c < ch; ++c) {
                        const std::uint16_t v = byteswap ? bswap16(p[c]) : p[c];
                        acc[c] = static_cast<std::uint16_t>(acc[c] + v);
                        p[c] = acc[c];
                    }
                    if (swap_rb && ch >= 3) {
                        std::swap(p[0], p[2]);
                    }
                }
            }
        }
        return;
    }
    if (byteswap && swap_rb && channels >= 3) {
        for (int64_t y = y0; y < y1; ++y) {
            std::uint16_t* row = data + y * row_elems;
            for (int64_t x = 0; x < width; ++x) {
                std::uint16_t* p = row + x * channels;
                const std::uint16_t r = bswap16(p[0]);
                const std::uint16_t g = bswap16(p[1]);
                const std::uint16_t b = bswap16(p[2]);
                p[0] = b;
                p[1] = g;
                p[2] = r;
                if (channels == 4) {
                    p[3] = bswap16(p[3]);
                }
            }
        }
    } else if (byteswap) {
        for (int64_t y = y0; y < y1; ++y) {
            std::uint16_t* row = data + y * row_elems;
            for (int64_t i = 0; i < row_elems; ++i) {
                row[i] = bswap16(row[i]);
            }
        }
    } else if (swap_rb && channels >= 3) {
        for (int64_t y = y0; y < y1; ++y) {
            std::uint16_t* row = data + y * row_elems;
            for (int64_t x = 0; x < width; ++x) {
                std::uint16_t* p = row + x * channels;
                std::swap(p[0], p[2]);
            }
        }
    }
}

void of_io_tiff_postprocess_inplace_py(nb::ndarray<nb::device::cpu, nb::c_contig> arr,
                                       bool byteswap, bool unpredict_hdiff, bool swap_rb,
                                       int num_threads) {
    const size_t ndim = arr.ndim();
    if (ndim != 2 && ndim != 3) {
        throw std::invalid_argument("of_io_tiff_postprocess_inplace expects 2D or 3D array");
    }
    const int64_t h = static_cast<int64_t>(arr.shape(0));
    const int64_t w = static_cast<int64_t>(arr.shape(1));
    const int64_t ch = ndim == 3 ? static_cast<int64_t>(arr.shape(2)) : 1;
    if (ch < 1 || ch > 4) {
        throw std::invalid_argument("of_io_tiff_postprocess_inplace supports 1..4 channels");
    }
    if (h == 0 || w == 0 || (!byteswap && !unpredict_hdiff && !swap_rb)) {
        return;
    }
    const nb::dlpack::dtype dt = arr.dtype();
    if (dt.code != static_cast<std::uint8_t>(nb::dlpack::dtype_code::UInt)
            || (dt.bits != 8 && dt.bits != 16)) {
        throw std::invalid_argument("of_io_tiff_postprocess_inplace supports uint8 or uint16");
    }
    void* ptr = arr.data();
    const int64_t band = std::max<int64_t>(16, (262144 / std::max<int64_t>(1, w * ch)));
    nb::gil_scoped_release release;
    if (dt.bits == 8) {
        auto* p8 = static_cast<std::uint8_t*>(ptr);
        parallel_bands(h, band, num_threads, [&](int64_t y0, int64_t y1) {
            tiff_postprocess_u8_band(p8, w, ch, y0, y1, unpredict_hdiff, swap_rb);
        });
    } else {
        auto* p16 = static_cast<std::uint16_t*>(ptr);
        parallel_bands(h, band, num_threads, [&](int64_t y0, int64_t y1) {
            tiff_postprocess_u16_band(p16, w, ch, y0, y1, byteswap, unpredict_hdiff, swap_rb);
        });
    }
}

int64_t of_io_packbits_decode_py(
        nb::ndarray<const std::uint8_t, nb::ndim<1>, nb::c_contig, nb::device::cpu> src,
        nb::ndarray<std::uint8_t, nb::ndim<1>, nb::c_contig, nb::device::cpu> dst) {
    const std::uint8_t* sp = src.data();
    const int64_t n = static_cast<int64_t>(src.shape(0));
    std::uint8_t* dp = dst.data();
    const int64_t cap = static_cast<int64_t>(dst.shape(0));
    nb::gil_scoped_release release;
    int64_t i = 0;
    int64_t out = 0;
    while (i < n && out < cap) {
        const std::uint8_t header = sp[i++];
        if (header <= 127) {
            int64_t count = static_cast<int64_t>(header) + 1;
            const int64_t avail_in = n - i;
            if (count > avail_in) {
                count = avail_in;
            }
            const int64_t avail_out = cap - out;
            if (count > avail_out) {
                count = avail_out;
            }
            if (count > 0) {
                std::memcpy(dp + out, sp + i, static_cast<size_t>(count));
                out += count;
            }
            i += count;
        } else if (header >= 129 && i < n) {
            int64_t count = 257 - static_cast<int64_t>(header);
            const std::uint8_t val = sp[i++];
            const int64_t avail_out = cap - out;
            if (count > avail_out) {
                count = avail_out;
            }
            if (count > 0) {
                std::memset(dp + out, val, static_cast<size_t>(count));
                out += count;
            }
        }
    }
    return out;
}

template <typename OutT>
void bayer_luma_half_typed(const std::uint16_t* vis, int64_t stride_y, int64_t stride_x,
                           int64_t gh, int64_t gw,
                           int rr, int rc, int g0r, int g0c, int g1r, int g1c, int br, int bc,
                           float blk_r, float blk_g0, float blk_g1, float blk_b,
                           float sc_r, float sc_g0, float sc_g1, float sc_b,
                           const OutT* lut, OutT* out, int num_threads) {
    constexpr float kWR = 0.299f;
    constexpr float kWG = 0.587f * 0.5f;
    constexpr float kWB = 0.114f;
    parallel_bands(gh, 64, num_threads, [&](int64_t y0, int64_t y1) {
        for (int64_t gy = y0; gy < y1; ++gy) {
            const int64_t base_r = (2 * gy + rr) * stride_y + rc * stride_x;
            const int64_t base_g0 = (2 * gy + g0r) * stride_y + g0c * stride_x;
            const int64_t base_g1 = (2 * gy + g1r) * stride_y + g1c * stride_x;
            const int64_t base_b = (2 * gy + br) * stride_y + bc * stride_x;
            const int64_t step_x = 2 * stride_x;
            OutT* orow = out + gy * gw;
            for (int64_t gx = 0; gx < gw; ++gx) {
                const int64_t ox = gx * step_x;
                const float r = clamp01((static_cast<float>(vis[base_r + ox]) - blk_r) * sc_r);
                const float g0 = clamp01((static_cast<float>(vis[base_g0 + ox]) - blk_g0) * sc_g0);
                const float g1 = clamp01((static_cast<float>(vis[base_g1 + ox]) - blk_g1) * sc_g1);
                const float b = clamp01((static_cast<float>(vis[base_b + ox]) - blk_b) * sc_b);
                const float luma = kWR * r + kWG * (g0 + g1) + kWB * b;
                orow[gx] = lut[round_u16_idx(luma)];
            }
        }
    });
}

void of_io_bayer_luma_half_py(
        nb::ndarray<const std::uint16_t, nb::ndim<2>, nb::device::cpu> vis,
        int rr, int rc, int g0r, int g0c, int g1r, int g1c, int br, int bc,
        double blk_r, double blk_g0, double blk_g1, double blk_b,
        double white_val, double wb_r, double wb_b, double exp_shift,
        nb::ndarray<nb::device::cpu, nb::c_contig> srgb_lut,
        nb::ndarray<nb::device::cpu, nb::c_contig> out,
        int num_threads) {
    if (srgb_lut.ndim() != 1 || srgb_lut.shape(0) < 65536 || out.ndim() != 2) {
        throw std::invalid_argument("invalid lut or output shape for of_io_bayer_luma_half");
    }
    const int64_t gh = static_cast<int64_t>(out.shape(0));
    const int64_t gw = static_cast<int64_t>(out.shape(1));
    if (gh == 0 || gw == 0) {
        return;
    }
    if ((2 * (gh - 1) + std::max({rr, g0r, g1r, br})) >= static_cast<int64_t>(vis.shape(0))
            || (2 * (gw - 1) + std::max({rc, g0c, g1c, bc})) >= static_cast<int64_t>(vis.shape(1))) {
        throw std::invalid_argument("output shape exceeds Bayer mosaic bounds");
    }
    const float sc_r = static_cast<float>(wb_r * exp_shift / std::max(1.0, white_val - blk_r));
    const float sc_g0 = static_cast<float>(exp_shift / std::max(1.0, white_val - blk_g0));
    const float sc_g1 = static_cast<float>(exp_shift / std::max(1.0, white_val - blk_g1));
    const float sc_b = static_cast<float>(wb_b * exp_shift / std::max(1.0, white_val - blk_b));
    const std::uint16_t* vptr = vis.data();
    const int64_t sy = vis.stride(0);
    const int64_t sx = vis.stride(1);
    const nb::dlpack::dtype dt = out.dtype();
    if (dt != srgb_lut.dtype() || dt.code != static_cast<std::uint8_t>(nb::dlpack::dtype_code::UInt)
            || (dt.bits != 8 && dt.bits != 16)) {
        throw std::invalid_argument("of_io_bayer_luma_half supports matching uint8 or uint16 lut/out");
    }
    const void* lptr = srgb_lut.data();
    void* optr = out.data();
    nb::gil_scoped_release release;
    if (dt.bits == 8) {
        bayer_luma_half_typed<std::uint8_t>(
            vptr, sy, sx, gh, gw, rr, rc, g0r, g0c, g1r, g1c, br, bc,
            static_cast<float>(blk_r), static_cast<float>(blk_g0),
            static_cast<float>(blk_g1), static_cast<float>(blk_b),
            sc_r, sc_g0, sc_g1, sc_b,
            static_cast<const std::uint8_t*>(lptr), static_cast<std::uint8_t*>(optr), num_threads);
    } else {
        bayer_luma_half_typed<std::uint16_t>(
            vptr, sy, sx, gh, gw, rr, rc, g0r, g0c, g1r, g1c, br, bc,
            static_cast<float>(blk_r), static_cast<float>(blk_g0),
            static_cast<float>(blk_g1), static_cast<float>(blk_b),
            sc_r, sc_g0, sc_g1, sc_b,
            static_cast<const std::uint16_t*>(lptr), static_cast<std::uint16_t*>(optr), num_threads);
    }
}

template <typename OutT>
void bayer_rgb_half_typed(const std::uint16_t* vis, int64_t stride_y, int64_t stride_x,
                          int64_t gh, int64_t gw,
                          int rr, int rc, int g0r, int g0c, int g1r, int g1c, int br, int bc,
                          float blk_r, float blk_g0, float blk_g1, float blk_b,
                          float sc_r, float sc_g0, float sc_g1, float sc_b,
                          const OutT* lut, OutT* out, int num_threads) {
    parallel_bands(gh, 64, num_threads, [&](int64_t y0, int64_t y1) {
        for (int64_t gy = y0; gy < y1; ++gy) {
            const int64_t base_r = (2 * gy + rr) * stride_y + rc * stride_x;
            const int64_t base_g0 = (2 * gy + g0r) * stride_y + g0c * stride_x;
            const int64_t base_g1 = (2 * gy + g1r) * stride_y + g1c * stride_x;
            const int64_t base_b = (2 * gy + br) * stride_y + bc * stride_x;
            const int64_t step_x = 2 * stride_x;
            OutT* orow = out + gy * gw * 3;
            for (int64_t gx = 0; gx < gw; ++gx) {
                const int64_t ox = gx * step_x;
                const float r = clamp01((static_cast<float>(vis[base_r + ox]) - blk_r) * sc_r);
                const float g0 = clamp01((static_cast<float>(vis[base_g0 + ox]) - blk_g0) * sc_g0);
                const float g1 = clamp01((static_cast<float>(vis[base_g1 + ox]) - blk_g1) * sc_g1);
                const float g = (g0 + g1) * 0.5f;
                const float b = clamp01((static_cast<float>(vis[base_b + ox]) - blk_b) * sc_b);
                // Store directly in BGR order.
                orow[gx * 3 + 0] = lut[round_u16_idx(b)];
                orow[gx * 3 + 1] = lut[round_u16_idx(g)];
                orow[gx * 3 + 2] = lut[round_u16_idx(r)];
            }
        }
    });
}

void of_io_bayer_bgr_half_py(
        nb::ndarray<const std::uint16_t, nb::ndim<2>, nb::device::cpu> vis,
        int rr, int rc, int g0r, int g0c, int g1r, int g1c, int br, int bc,
        double blk_r, double blk_g0, double blk_g1, double blk_b,
        double white_val, double wb_r, double wb_b, double exp_shift,
        nb::ndarray<nb::device::cpu, nb::c_contig> srgb_lut,
        nb::ndarray<nb::device::cpu, nb::c_contig> out,
        int num_threads) {
    if (srgb_lut.ndim() != 1 || srgb_lut.shape(0) < 65536 || out.ndim() != 3 || out.shape(2) != 3) {
        throw std::invalid_argument("invalid lut or output shape for of_io_bayer_bgr_half");
    }
    const int64_t gh = static_cast<int64_t>(out.shape(0));
    const int64_t gw = static_cast<int64_t>(out.shape(1));
    if (gh == 0 || gw == 0) {
        return;
    }
    if ((2 * (gh - 1) + std::max({rr, g0r, g1r, br})) >= static_cast<int64_t>(vis.shape(0))
            || (2 * (gw - 1) + std::max({rc, g0c, g1c, bc})) >= static_cast<int64_t>(vis.shape(1))) {
        throw std::invalid_argument("output shape exceeds Bayer mosaic bounds");
    }
    const float sc_r = static_cast<float>(wb_r * exp_shift / std::max(1.0, white_val - blk_r));
    const float sc_g0 = static_cast<float>(exp_shift / std::max(1.0, white_val - blk_g0));
    const float sc_g1 = static_cast<float>(exp_shift / std::max(1.0, white_val - blk_g1));
    const float sc_b = static_cast<float>(wb_b * exp_shift / std::max(1.0, white_val - blk_b));
    const std::uint16_t* vptr = vis.data();
    const int64_t sy = vis.stride(0);
    const int64_t sx = vis.stride(1);
    const nb::dlpack::dtype dt = out.dtype();
    if (dt != srgb_lut.dtype() || dt.code != static_cast<std::uint8_t>(nb::dlpack::dtype_code::UInt)
            || (dt.bits != 8 && dt.bits != 16)) {
        throw std::invalid_argument("of_io_bayer_bgr_half supports matching uint8 or uint16 lut/out");
    }
    const void* lptr = srgb_lut.data();
    void* optr = out.data();
    nb::gil_scoped_release release;
    if (dt.bits == 8) {
        bayer_rgb_half_typed<std::uint8_t>(
            vptr, sy, sx, gh, gw, rr, rc, g0r, g0c, g1r, g1c, br, bc,
            static_cast<float>(blk_r), static_cast<float>(blk_g0),
            static_cast<float>(blk_g1), static_cast<float>(blk_b),
            sc_r, sc_g0, sc_g1, sc_b,
            static_cast<const std::uint8_t*>(lptr), static_cast<std::uint8_t*>(optr), num_threads);
    } else {
        bayer_rgb_half_typed<std::uint16_t>(
            vptr, sy, sx, gh, gw, rr, rc, g0r, g0c, g1r, g1c, br, bc,
            static_cast<float>(blk_r), static_cast<float>(blk_g0),
            static_cast<float>(blk_g1), static_cast<float>(blk_b),
            sc_r, sc_g0, sc_g1, sc_b,
            static_cast<const std::uint16_t*>(lptr), static_cast<std::uint16_t*>(optr), num_threads);
    }
}

template <typename OutT>
void xtrans_luma_half_typed(const std::uint16_t* vis, int64_t stride_y, int64_t stride_x,
                            int64_t gh, int64_t gw, const std::uint8_t colors[36],
                            const float blk[3], const float sc[3],
                            const OutT* lut, OutT* out, int num_threads) {
    constexpr double kW[3] = {
        static_cast<double>(0.299f),
        static_cast<double>(0.587f),
        static_cast<double>(0.114f),
    };
    parallel_bands(gh, 64, num_threads, [&](int64_t y0, int64_t y1) {
        for (int64_t gy = y0; gy < y1; ++gy) {
            const int r0 = static_cast<int>((2 * gy) % 6);
            const int r1 = static_cast<int>((2 * gy + 1) % 6);
            const std::uint16_t* row0 = vis + (2 * gy) * stride_y;
            const std::uint16_t* row1 = vis + (2 * gy + 1) * stride_y;
            OutT* orow = out + gy * gw;
            for (int64_t gx = 0; gx < gw; ++gx) {
                const int c0 = static_cast<int>((2 * gx) % 6);
                const int c1 = static_cast<int>((2 * gx + 1) % 6);
                double sums[3] = {0.0, 0.0, 0.0};
                int cnts[3] = {0, 0, 0};
                const int ch00 = colors[r0 * 6 + c0];
                const int ch01 = colors[r0 * 6 + c1];
                const int ch10 = colors[r1 * 6 + c0];
                const int ch11 = colors[r1 * 6 + c1];
                sums[ch00] += static_cast<double>(row0[(2 * gx) * stride_x]);
                cnts[ch00] += 1;
                sums[ch01] += static_cast<double>(row0[(2 * gx + 1) * stride_x]);
                cnts[ch01] += 1;
                sums[ch10] += static_cast<double>(row1[(2 * gx) * stride_x]);
                cnts[ch10] += 1;
                sums[ch11] += static_cast<double>(row1[(2 * gx + 1) * stride_x]);
                cnts[ch11] += 1;
                const double g_mean = sums[1] / static_cast<double>(std::max(cnts[1], 1));
                double luma = 0.0;
                for (int ch = 0; ch < 3; ++ch) {
                    const double mean = cnts[ch] > 0 ? (sums[ch] / static_cast<double>(cnts[ch])) : g_mean;
                    double v = (mean - static_cast<double>(blk[ch])) * static_cast<double>(sc[ch]);
                    v = v < 0.0 ? 0.0 : (v > 1.0 ? 1.0 : v);
                    luma += kW[ch] * v;
                }
                const double cl = luma < 0.0 ? 0.0 : (luma > 1.0 ? 1.0 : luma);
                const int idx = std::max(0, std::min(65535, static_cast<int>(std::rint(cl * static_cast<double>(65535.0f)))));
                orow[gx] = lut[idx];
            }
        }
    });
}

void of_io_xtrans_luma_half_py(
        nb::ndarray<const std::uint16_t, nb::ndim<2>, nb::device::cpu> vis,
        nb::ndarray<const std::uint8_t, nb::ndim<2>, nb::c_contig, nb::device::cpu> colors_6x6,
        double blk_r, double blk_g, double blk_b,
        double white_val, double wb_r, double wb_g, double wb_b, double exp_shift,
        nb::ndarray<nb::device::cpu, nb::c_contig> srgb_lut,
        nb::ndarray<nb::device::cpu, nb::c_contig> out,
        int num_threads) {
    if (colors_6x6.shape(0) != 6 || colors_6x6.shape(1) != 6
            || srgb_lut.ndim() != 1 || srgb_lut.shape(0) < 65536 || out.ndim() != 2) {
        throw std::invalid_argument("invalid inputs for of_io_xtrans_luma_half");
    }
    const int64_t gh = static_cast<int64_t>(out.shape(0));
    const int64_t gw = static_cast<int64_t>(out.shape(1));
    if (gh == 0 || gw == 0) {
        return;
    }
    if (2 * gh > static_cast<int64_t>(vis.shape(0)) || 2 * gw > static_cast<int64_t>(vis.shape(1))) {
        throw std::invalid_argument("output shape exceeds X-Trans mosaic bounds");
    }
    std::uint8_t cmap[36];
    const std::uint8_t* cp = colors_6x6.data();
    for (int i = 0; i < 36; ++i) {
        if (cp[i] > 2) {
            throw std::invalid_argument("X-Trans color index must be 0, 1, or 2");
        }
        cmap[i] = cp[i];
    }
    const float blk[3] = {static_cast<float>(blk_r), static_cast<float>(blk_g), static_cast<float>(blk_b)};
    const float sc[3] = {
        static_cast<float>(wb_r * exp_shift / std::max(1.0, white_val - blk_r)),
        static_cast<float>(wb_g * exp_shift / std::max(1.0, white_val - blk_g)),
        static_cast<float>(wb_b * exp_shift / std::max(1.0, white_val - blk_b)),
    };
    const std::uint16_t* vptr = vis.data();
    const int64_t sy = vis.stride(0);
    const int64_t sx = vis.stride(1);
    const nb::dlpack::dtype dt = out.dtype();
    if (dt != srgb_lut.dtype() || dt.code != static_cast<std::uint8_t>(nb::dlpack::dtype_code::UInt)
            || (dt.bits != 8 && dt.bits != 16)) {
        throw std::invalid_argument("of_io_xtrans_luma_half supports matching uint8 or uint16 lut/out");
    }
    const void* lptr = srgb_lut.data();
    void* optr = out.data();
    nb::gil_scoped_release release;
    if (dt.bits == 8) {
        xtrans_luma_half_typed<std::uint8_t>(
            vptr, sy, sx, gh, gw, cmap, blk, sc,
            static_cast<const std::uint8_t*>(lptr), static_cast<std::uint8_t*>(optr), num_threads);
    } else {
        xtrans_luma_half_typed<std::uint16_t>(
            vptr, sy, sx, gh, gw, cmap, blk, sc,
            static_cast<const std::uint16_t*>(lptr), static_cast<std::uint16_t*>(optr), num_threads);
    }
}

}  // namespace
}  // namespace openfocus::io

namespace openfocus {

void register_io_kernels(nb::module_& m) {
    m.def("of_io_tiff_postprocess_inplace", &io::of_io_tiff_postprocess_inplace_py,
          nb::arg("arr"), nb::arg("byteswap") = false,
          nb::arg("unpredict_hdiff") = false, nb::arg("swap_rb") = false,
          nb::arg("num_threads") = 0);
    m.def("of_io_packbits_decode", &io::of_io_packbits_decode_py,
          nb::arg("src"), nb::arg("dst"));
    m.def("of_io_bayer_luma_half", &io::of_io_bayer_luma_half_py,
          nb::arg("vis"), nb::arg("rr"), nb::arg("rc"),
          nb::arg("g0r"), nb::arg("g0c"), nb::arg("g1r"), nb::arg("g1c"),
          nb::arg("br"), nb::arg("bc"),
          nb::arg("blk_r"), nb::arg("blk_g0"), nb::arg("blk_g1"), nb::arg("blk_b"),
          nb::arg("white_val"), nb::arg("wb_r"), nb::arg("wb_b"), nb::arg("exp_shift"),
          nb::arg("srgb_lut"), nb::arg("out"), nb::arg("num_threads") = 0);
    m.def("of_io_bayer_bgr_half", &io::of_io_bayer_bgr_half_py,
          nb::arg("vis"), nb::arg("rr"), nb::arg("rc"),
          nb::arg("g0r"), nb::arg("g0c"), nb::arg("g1r"), nb::arg("g1c"),
          nb::arg("br"), nb::arg("bc"),
          nb::arg("blk_r"), nb::arg("blk_g0"), nb::arg("blk_g1"), nb::arg("blk_b"),
          nb::arg("white_val"), nb::arg("wb_r"), nb::arg("wb_b"), nb::arg("exp_shift"),
          nb::arg("srgb_lut"), nb::arg("out"), nb::arg("num_threads") = 0);
    m.def("of_io_xtrans_luma_half", &io::of_io_xtrans_luma_half_py,
          nb::arg("vis"), nb::arg("colors_6x6"),
          nb::arg("blk_r"), nb::arg("blk_g"), nb::arg("blk_b"),
          nb::arg("white_val"), nb::arg("wb_r"), nb::arg("wb_g"), nb::arg("wb_b"),
          nb::arg("exp_shift"), nb::arg("srgb_lut"), nb::arg("out"),
          nb::arg("num_threads") = 0);
}

}  // namespace openfocus
