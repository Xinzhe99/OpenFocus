// Native C++17 I/O & decode hot-path kernels (zero external library deps).
// Provides fused TIFF/Linear-DNG post-processing (byteswap + predictor=2
// horizontal undifferencing + RGB->BGR swap), PackBits RLE decoding, and
// zero-temp-plane Bayer / X-Trans RAW proxy generation.

#include "io_kernels.hpp"
#include "thread_pool.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <utility>
#if defined(_MSC_VER)
#include <intrin.h>
#endif

#pragma STDC FP_CONTRACT OFF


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


template <typename OutT>
void mono_luma_full_typed(const std::uint16_t* vis, int64_t stride_y, int64_t stride_x,
                          int64_t height, int64_t width, float black, float scale,
                          const OutT* lut, OutT* out, int num_threads) {
    parallel_bands(height, 64, num_threads, [&](int64_t y0, int64_t y1) {
        for (int64_t y = y0; y < y1; ++y) {
            const std::uint16_t* row = vis + y * stride_y;
            OutT* orow = out + y * width;
            for (int64_t x = 0; x < width; ++x) {
                const float v = (static_cast<float>(row[x * stride_x]) - black) * scale;
                orow[x] = lut[round_u16_idx(v)];
            }
        }
    });
}

}  // namespace

void tiff_postprocess_inplace(const ArrayView& arr,
                              bool byteswap, bool unpredict_hdiff, bool swap_rb,
                              int num_threads) {
    const int ndim = arr.ndim;
    if (ndim != 2 && ndim != 3) {
        throw std::invalid_argument("of_io_tiff_postprocess_inplace expects 2D or 3D array");
    }
    const int64_t h = arr.shape[0];
    const int64_t w = arr.shape[1];
    const int64_t ch = ndim == 3 ? arr.shape[2] : 1;
    if (ch < 1 || ch > 4) {
        throw std::invalid_argument("of_io_tiff_postprocess_inplace supports 1..4 channels");
    }
    if (h == 0 || w == 0 || (!byteswap && !unpredict_hdiff && !swap_rb)) {
        return;
    }
    if (arr.is_float || arr.is_signed || (arr.itemsize != 1 && arr.itemsize != 2)) {
        throw std::invalid_argument("of_io_tiff_postprocess_inplace supports uint8 or uint16");
    }
    void* ptr = arr.data;
    const int64_t band = std::max<int64_t>(16, (262144 / std::max<int64_t>(1, w * ch)));
    if (arr.itemsize == 1) {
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

namespace {

inline int lowest_bit(std::uint64_t value) {
#if defined(_MSC_VER)
    unsigned long index = 0;
    _BitScanForward64(&index, value);
    return static_cast<int>(index);
#else
    return __builtin_ctzll(value);
#endif
}

inline std::uint64_t zero_byte_high_bits(std::uint64_t value) {
    constexpr std::uint64_t kLow = 0x7F7F7F7F7F7F7F7FULL;
    constexpr std::uint64_t kHigh = 0x8080808080808080ULL;
    return ~(((value & kLow) + kLow) | value) & kHigh;
}

int64_t next_packbits_run(const std::uint8_t* sp, int64_t n, int64_t pos) {
    while (pos + 8 <= n) {
        std::uint64_t value = 0;
        std::memcpy(&value, sp + pos, sizeof(value));
        const std::uint64_t x = value ^ (value >> 8);
        const std::uint64_t zero_high = zero_byte_high_bits(x);
        const std::uint64_t triple_high = zero_high & (zero_high >> 8) & 0x0000FFFFFFFFFFFFULL;
        if (triple_high != 0) {
            return pos + lowest_bit(triple_high) / 8;
        }
        pos += 6;
    }
    for (; pos + 2 < n; ++pos) {
        if (sp[pos] == sp[pos + 1] && sp[pos + 1] == sp[pos + 2]) {
            return pos;
        }
    }
    return n;
}

int64_t extend_packbits_run(const std::uint8_t* sp, int64_t n, int64_t pos, std::uint8_t value) {
    const std::uint64_t repeated = 0x0101010101010101ULL * static_cast<std::uint64_t>(value);
    while (pos + 8 <= n) {
        std::uint64_t current = 0;
        std::memcpy(&current, sp + pos, sizeof(current));
        if (current != repeated) {
            return pos + lowest_bit(current ^ repeated) / 8;
        }
        pos += 8;
    }
    while (pos < n && sp[pos] == value) {
        ++pos;
    }
    return pos;
}

void packbits_encode_into(const std::uint8_t* sp, int64_t n, std::vector<std::uint8_t>& out) {
    if (n <= 0) {
        return;
    }
    out.reserve(out.size() + static_cast<size_t>(n + n / 64 + 2));
    if (n == 1) {
        out.push_back(0u);
        out.push_back(sp[0]);
        return;
    }
    auto emit_literals = [&](int64_t start, int64_t stop) {
        for (int64_t pos = start; pos < stop; pos += 128) {
            const int64_t chunk = std::min<int64_t>(128, stop - pos);
            out.push_back(static_cast<std::uint8_t>(chunk - 1));
            out.insert(out.end(), sp + pos, sp + pos + chunk);
        }
    };
    auto emit_run = [&](std::uint8_t value, int64_t count) -> bool {
        const int64_t full = count / 128;
        const int64_t rem = count % 128;
        for (int64_t i = 0; i < full; ++i) {
            out.push_back(129u);
            out.push_back(value);
        }
        if (rem >= 3) {
            out.push_back(static_cast<std::uint8_t>((257 - rem) & 0xFF));
            out.push_back(value);
            return true;
        }
        return rem == 0;
    };
    int64_t literal_start = 0;
    int64_t search = 0;
    while (search < n) {
        const int64_t pos = next_packbits_run(sp, n, search);
        if (pos >= n) {
            break;
        }
        const int64_t run_end = extend_packbits_run(sp, n, pos + 3, sp[pos]);
        const int64_t run_len = run_end - pos;
        if (pos > literal_start) {
            emit_literals(literal_start, pos);
        }
        const bool consumed = emit_run(sp[pos], run_len);
        literal_start = consumed ? run_end : run_end - (run_len % 128);
        search = run_end;
    }
    if (literal_start < n) {
        emit_literals(literal_start, n);
    }
}

}  // namespace

std::vector<std::uint8_t> packbits_encode(const ArrayView& src) {
    const std::uint8_t* sp = static_cast<const std::uint8_t*>(src.data);
    std::vector<std::uint8_t> out;
    packbits_encode_into(sp, src.shape[0], out);
    return out;
}

std::pair<std::vector<std::uint8_t>, std::vector<std::uint8_t>> packbits_encode_rows(
    const ArrayView& src,
    int32_t count_bytes
) {
    if (src.ndim != 2) {
        throw std::invalid_argument("packbits_encode_rows expects a 2D array");
    }
    if (count_bytes != 2 && count_bytes != 4) {
        throw std::invalid_argument("packbits_encode_rows count_bytes must be 2 or 4");
    }
    const int64_t height = src.shape[0];
    const int64_t width = src.shape[1];
    const int64_t row_stride = src.stride[0];
    const int64_t element_step = src.stride[1];
    const std::uint8_t* base = static_cast<const std::uint8_t*>(src.data);
    std::vector<std::uint8_t> counts;
    std::vector<std::uint8_t> packed;
    if (height <= 0) {
        return {std::move(counts), std::move(packed)};
    }
    if (width <= 0) {
        counts.assign(static_cast<size_t>(height) * static_cast<size_t>(count_bytes), 0u);
        return {std::move(counts), std::move(packed)};
    }
    if (element_step == 0) {
        throw std::invalid_argument("packbits_encode_rows requires non-zero element stride");
    }
    counts.reserve(static_cast<size_t>(height) * static_cast<size_t>(count_bytes));
    packed.reserve(static_cast<size_t>(height) * static_cast<size_t>(width + width / 128 + 2));
    std::vector<std::uint8_t> row_in;
    if (element_step != 1) {
        row_in.resize(static_cast<size_t>(width));
    }
    for (int64_t y = 0; y < height; ++y) {
        const std::size_t row_start = packed.size();
        const std::uint8_t* row = base + y * row_stride;
        if (element_step != 1) {
            for (int64_t x = 0; x < width; ++x) {
                row_in[static_cast<size_t>(x)] = row[x * element_step];
            }
            row = row_in.data();
        }
        packbits_encode_into(row, width, packed);
        const uint64_t encoded_len = packed.size() - row_start;
        if (count_bytes == 2 && encoded_len > 0xFFFFu) {
            throw std::overflow_error("PackBits row encoded length exceeds uint16 count");
        }
        if (count_bytes == 4 && encoded_len > 0xFFFFFFFFu) {
            throw std::overflow_error("PackBits row encoded length exceeds uint32 count");
        }
        for (int shift = count_bytes - 1; shift >= 0; --shift) {
            counts.push_back(static_cast<std::uint8_t>((encoded_len >> (8 * shift)) & 0xFFu));
        }
    }
    return {std::move(counts), std::move(packed)};
}

int32_t png_scanline_opaque(const ArrayView& buf, int64_t offset, int64_t row_bytes,
                            int64_t row_idx, int64_t bpp, int64_t sample_bytes) {
    if (buf.ndim != 1 || buf.itemsize != 1 || buf.is_float || buf.is_signed) {
        throw std::invalid_argument("png_scanline_opaque expects a 1D uint8 buffer");
    }
    if (offset < 0 || row_bytes < 2 || row_idx < 0 || bpp < 1 || sample_bytes < 1
            || sample_bytes > bpp || offset > buf.shape[0] - row_bytes
            || ((row_bytes - 1) % bpp) != 0) {
        throw std::invalid_argument("Invalid PNG scanline parameters");
    }
    const int64_t width = (row_bytes - 1) / bpp;
    if (width <= 0) {
        throw std::invalid_argument("PNG scanline width must be positive");
    }
    const std::uint8_t* row = static_cast<const std::uint8_t*>(buf.data) + offset;
    const int filter = row[0];
    if (filter > 4) {
        return -1;
    }
    for (int64_t sample = 0; sample < sample_bytes; ++sample) {
        const int64_t alpha_off = bpp - sample_bytes + sample;
        const auto lane = [&](int64_t x) -> int {
            return row[1 + x * bpp + alpha_off];
        };
        const auto all_equal = [&](int64_t start, int value) {
            for (int64_t x = start; x < width; ++x) {
                if (lane(x) != value) return false;
            }
            return true;
        };
        bool ok = false;
        if (filter == 0 || (row_idx == 0 && filter == 2)) {
            ok = all_equal(0, 255);
        } else if (filter == 1 || (row_idx == 0 && filter == 4)) {
            ok = lane(0) == 255 && all_equal(1, 0);
        } else if (row_idx == 0) {
            ok = lane(0) == 255 && all_equal(1, 128);
        } else if (filter == 2 || filter == 4) {
            ok = all_equal(0, 0);
        } else {
            ok = lane(0) == 128 && all_equal(1, 0);
        }
        if (!ok) {
            return 0;
        }
    }
    return 1;
}

int64_t packbits_decode(const ArrayView& src, const ArrayView& dst) {
    const std::uint8_t* sp = static_cast<const std::uint8_t*>(src.data);
    const int64_t n = src.shape[0];
    std::uint8_t* dp = static_cast<std::uint8_t*>(dst.data);
    const int64_t cap = dst.shape[0];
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

void bayer_luma_half(
        const ArrayView& vis,
        int rr, int rc, int g0r, int g0c, int g1r, int g1c, int br, int bc,
        double blk_r, double blk_g0, double blk_g1, double blk_b,
        double white_val, double wb_r, double wb_b, double exp_shift,
        const ArrayView& srgb_lut, const ArrayView& out,
        int num_threads) {
    if (srgb_lut.ndim != 1 || srgb_lut.shape[0] < 65536 || out.ndim != 2) {
        throw std::invalid_argument("invalid lut or output shape for of_io_bayer_luma_half");
    }
    const int64_t gh = out.shape[0];
    const int64_t gw = out.shape[1];
    if (gh == 0 || gw == 0) {
        return;
    }
    if ((2 * (gh - 1) + std::max({rr, g0r, g1r, br})) >= vis.shape[0]
            || (2 * (gw - 1) + std::max({rc, g0c, g1c, bc})) >= vis.shape[1]) {
        throw std::invalid_argument("output shape exceeds Bayer mosaic bounds");
    }
    const float sc_r = static_cast<float>(wb_r * exp_shift / std::max(1.0, white_val - blk_r));
    const float sc_g0 = static_cast<float>(exp_shift / std::max(1.0, white_val - blk_g0));
    const float sc_g1 = static_cast<float>(exp_shift / std::max(1.0, white_val - blk_g1));
    const float sc_b = static_cast<float>(wb_b * exp_shift / std::max(1.0, white_val - blk_b));
    const std::uint16_t* vptr = static_cast<const std::uint16_t*>(vis.data);
    const int64_t sy = vis.stride[0];
    const int64_t sx = vis.stride[1];
    const bool lut_u8 = srgb_lut.itemsize == 1 && !srgb_lut.is_float && !srgb_lut.is_signed;
    const bool lut_u16 = srgb_lut.itemsize == 2 && !srgb_lut.is_float && !srgb_lut.is_signed;
    const bool out_u8 = out.itemsize == 1 && !out.is_float && !out.is_signed;
    const bool out_u16 = out.itemsize == 2 && !out.is_float && !out.is_signed;
    if (!((lut_u8 && out_u8) || (lut_u16 && out_u16))) {
        throw std::invalid_argument("of_io_bayer_luma_half supports matching uint8 or uint16 lut/out");
    }
    const void* lptr = srgb_lut.data;
    void* optr = out.data;
    if (out_u8) {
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

void bayer_bgr_half(
        const ArrayView& vis,
        int rr, int rc, int g0r, int g0c, int g1r, int g1c, int br, int bc,
        double blk_r, double blk_g0, double blk_g1, double blk_b,
        double white_val, double wb_r, double wb_b, double exp_shift,
        const ArrayView& srgb_lut, const ArrayView& out,
        int num_threads) {
    if (srgb_lut.ndim != 1 || srgb_lut.shape[0] < 65536 || out.ndim != 3 || out.shape[2] != 3) {
        throw std::invalid_argument("invalid lut or output shape for of_io_bayer_bgr_half");
    }
    const int64_t gh = out.shape[0];
    const int64_t gw = out.shape[1];
    if (gh == 0 || gw == 0) {
        return;
    }
    if ((2 * (gh - 1) + std::max({rr, g0r, g1r, br})) >= vis.shape[0]
            || (2 * (gw - 1) + std::max({rc, g0c, g1c, bc})) >= vis.shape[1]) {
        throw std::invalid_argument("output shape exceeds Bayer mosaic bounds");
    }
    const float sc_r = static_cast<float>(wb_r * exp_shift / std::max(1.0, white_val - blk_r));
    const float sc_g0 = static_cast<float>(exp_shift / std::max(1.0, white_val - blk_g0));
    const float sc_g1 = static_cast<float>(exp_shift / std::max(1.0, white_val - blk_g1));
    const float sc_b = static_cast<float>(wb_b * exp_shift / std::max(1.0, white_val - blk_b));
    const std::uint16_t* vptr = static_cast<const std::uint16_t*>(vis.data);
    const int64_t sy = vis.stride[0];
    const int64_t sx = vis.stride[1];
    const bool lut_u8 = srgb_lut.itemsize == 1 && !srgb_lut.is_float && !srgb_lut.is_signed;
    const bool lut_u16 = srgb_lut.itemsize == 2 && !srgb_lut.is_float && !srgb_lut.is_signed;
    const bool out_u8 = out.itemsize == 1 && !out.is_float && !out.is_signed;
    const bool out_u16 = out.itemsize == 2 && !out.is_float && !out.is_signed;
    if (!((lut_u8 && out_u8) || (lut_u16 && out_u16))) {
        throw std::invalid_argument("of_io_bayer_bgr_half supports matching uint8 or uint16 lut/out");
    }
    const void* lptr = srgb_lut.data;
    void* optr = out.data;
    if (out_u8) {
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

namespace {

inline float psd_score_value(const std::uint8_t* sp, const std::uint8_t* rp,
                             int64_t sc, int64_t rc, float lap_value) {
    const int d0 = std::abs(static_cast<int>(sp[0]) - static_cast<int>(rp[0]));
    const int d1 = std::abs(static_cast<int>(sp[sc]) - static_cast<int>(rp[rc]));
    const int d2 = std::abs(static_cast<int>(sp[2 * sc]) - static_cast<int>(rp[2 * rc]));
    float score = static_cast<float>(d0);
    score += static_cast<float>(d1);
    score += static_cast<float>(d2);
    score *= static_cast<float>(1.0 / 3.0);
    float lap = std::fabs(lap_value);
    lap = lap > 64.0f ? 64.0f : lap;
    score -= static_cast<float>(0.05) * lap;
    return score;
}

}  // namespace

void psd_score_rows(const ArrayView& src, const ArrayView& reference,
                    const ArrayView& lap, const ArrayView& out) {
    if (src.ndim != 3 || reference.ndim != 3 || src.shape[2] != 3 || reference.shape[2] != 3
            || src.itemsize != 1 || reference.itemsize != 1 || src.is_float || reference.is_float
            || src.is_signed || reference.is_signed || lap.ndim != 2 || out.ndim != 2
            || lap.itemsize != 4 || out.itemsize != 4 || !lap.is_float || !out.is_float
            || src.shape[0] != reference.shape[0] || src.shape[1] != reference.shape[1]
            || src.shape[0] != lap.shape[0] || src.shape[1] != lap.shape[1]
            || lap.shape[0] != out.shape[0] || lap.shape[1] != out.shape[1]) {
        throw std::invalid_argument("psd_score_rows expects matching BGR u8 and float32 planes");
    }
    const int64_t height = src.shape[0];
    const int64_t width = src.shape[1];
    if (height == 0 || width == 0) {
        return;
    }
    const auto* sbase = static_cast<const std::uint8_t*>(src.data);
    const auto* rbase = static_cast<const std::uint8_t*>(reference.data);
    const auto* lbase = static_cast<const float*>(lap.data);
    auto* obase = static_cast<float*>(out.data);
    const bool packed_src = src.stride[1] == 3 && src.stride[2] == 1;
    const bool packed_ref = reference.stride[1] == 3 && reference.stride[2] == 1;
    const bool packed_lap = lap.stride[1] == 1;
    const bool packed_out = out.stride[1] == 1;
    if (packed_src && packed_ref && packed_lap && packed_out) {
        for (int64_t y = 0; y < height; ++y) {
            const std::uint8_t* sr = sbase + y * src.stride[0];
            const std::uint8_t* rr = rbase + y * reference.stride[0];
            const float* lr = lbase + y * lap.stride[0];
            float* orow = obase + y * out.stride[0];
            for (int64_t x = 0; x < width; ++x) {
                const int64_t off = x * 3;
                const float lapv = lr[x];
                float score = static_cast<float>(std::abs(static_cast<int>(sr[off]) - static_cast<int>(rr[off])));
                score += static_cast<float>(std::abs(static_cast<int>(sr[off + 1]) - static_cast<int>(rr[off + 1])));
                score += static_cast<float>(std::abs(static_cast<int>(sr[off + 2]) - static_cast<int>(rr[off + 2])));
                score *= static_cast<float>(1.0 / 3.0);
                float l = std::fabs(lapv);
                l = l > 64.0f ? 64.0f : l;
                score -= static_cast<float>(0.05) * l;
                orow[x] = score;
            }
        }
        return;
    }
    for (int64_t y = 0; y < height; ++y) {
        const std::uint8_t* sr = sbase + y * src.stride[0];
        const std::uint8_t* rr = rbase + y * reference.stride[0];
        const float* lr = lbase + y * lap.stride[0];
        float* orow = obase + y * out.stride[0];
        for (int64_t x = 0; x < width; ++x) {
            orow[x * out.stride[1]] = psd_score_value(
                sr + x * src.stride[1], rr + x * reference.stride[1],
                src.stride[2], reference.stride[2], lr[x * lap.stride[1]]);
        }
    }
}

namespace {

template <typename WinnerT>
void psd_winner_update_typed(const ArrayView& score, const ArrayView& best,
                             const ArrayView& winner, int64_t frame_index) {
    const int64_t height = score.shape[0];
    const int64_t width = score.shape[1];
    const auto* sbase = static_cast<const float*>(score.data);
    auto* bbase = static_cast<float*>(best.data);
    auto* wbase = static_cast<WinnerT*>(winner.data);
    for (int64_t y = 0; y < height; ++y) {
        const float* sr = sbase + y * score.stride[0];
        float* br = bbase + y * best.stride[0];
        WinnerT* wr = wbase + y * winner.stride[0];
        for (int64_t x = 0; x < width; ++x) {
            const float value = sr[x * score.stride[1]];
            const int64_t boff = x * best.stride[1];
            const float current = br[boff];
            if (value < current) {
                br[boff] = value;
                wr[x * winner.stride[1]] = static_cast<WinnerT>(frame_index);
            }
        }
    }
}

}  // namespace

void psd_winner_update(const ArrayView& score, const ArrayView& best,
                       const ArrayView& winner, int64_t frame_index) {
    if (score.ndim != 2 || best.ndim != 2 || winner.ndim != 2
            || score.shape[0] != best.shape[0] || score.shape[1] != best.shape[1]
            || score.shape[0] != winner.shape[0] || score.shape[1] != winner.shape[1]
            || score.itemsize != 4 || best.itemsize != 4 || !score.is_float || !best.is_float
            || !winner.is_signed || (winner.itemsize != 2 && winner.itemsize != 4)) {
        throw std::invalid_argument("psd_winner_update expects matching float32 score/best and int16/int32 winner planes");
    }
    if (score.shape[0] == 0 || score.shape[1] == 0) {
        return;
    }
    if (winner.itemsize == 2) {
        psd_winner_update_typed<int16_t>(score, best, winner, frame_index);
    } else {
        psd_winner_update_typed<int32_t>(score, best, winner, frame_index);
    }
}

void xtrans_luma_half(
        const ArrayView& vis, const ArrayView& colors_6x6,
        double blk_r, double blk_g, double blk_b,
        double white_val, double wb_r, double wb_g, double wb_b, double exp_shift,
        const ArrayView& srgb_lut, const ArrayView& out,
        int num_threads) {
    if (colors_6x6.shape[0] != 6 || colors_6x6.shape[1] != 6
            || srgb_lut.ndim != 1 || srgb_lut.shape[0] < 65536 || out.ndim != 2) {
        throw std::invalid_argument("invalid inputs for of_io_xtrans_luma_half");
    }
    const int64_t gh = out.shape[0];
    const int64_t gw = out.shape[1];
    if (gh == 0 || gw == 0) {
        return;
    }
    if (2 * gh > vis.shape[0] || 2 * gw > vis.shape[1]) {
        throw std::invalid_argument("output shape exceeds X-Trans mosaic bounds");
    }
    std::uint8_t cmap[36];
    const std::uint8_t* cp = static_cast<const std::uint8_t*>(colors_6x6.data);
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
    const std::uint16_t* vptr = static_cast<const std::uint16_t*>(vis.data);
    const int64_t sy = vis.stride[0];
    const int64_t sx = vis.stride[1];
    const bool lut_u8 = srgb_lut.itemsize == 1 && !srgb_lut.is_float && !srgb_lut.is_signed;
    const bool lut_u16 = srgb_lut.itemsize == 2 && !srgb_lut.is_float && !srgb_lut.is_signed;
    const bool out_u8 = out.itemsize == 1 && !out.is_float && !out.is_signed;
    const bool out_u16 = out.itemsize == 2 && !out.is_float && !out.is_signed;
    if (!((lut_u8 && out_u8) || (lut_u16 && out_u16))) {
        throw std::invalid_argument("of_io_xtrans_luma_half supports matching uint8 or uint16 lut/out");
    }
    const void* lptr = srgb_lut.data;
    void* optr = out.data;
    if (out_u8) {
        xtrans_luma_half_typed<std::uint8_t>(
            vptr, sy, sx, gh, gw, cmap, blk, sc,
            static_cast<const std::uint8_t*>(lptr), static_cast<std::uint8_t*>(optr), num_threads);
    } else {
        xtrans_luma_half_typed<std::uint16_t>(
            vptr, sy, sx, gh, gw, cmap, blk, sc,
            static_cast<const std::uint16_t*>(lptr), static_cast<std::uint16_t*>(optr), num_threads);
    }
}

void mono_luma_full(
        const ArrayView& vis, double black_val, double white_val, double exp_shift,
        const ArrayView& srgb_lut, const ArrayView& out, int num_threads) {
    if (vis.ndim != 2 || out.ndim != 2 || srgb_lut.ndim != 1 || srgb_lut.shape[0] < 65536
            || vis.shape[0] != out.shape[0] || vis.shape[1] != out.shape[1]) {
        throw std::invalid_argument("invalid inputs for of_io_mono_luma_full");
    }
    if (vis.itemsize != 2 || vis.is_float || vis.is_signed) {
        throw std::invalid_argument("of_io_mono_luma_full expects uint16 vis");
    }
    const int64_t height = out.shape[0];
    const int64_t width = out.shape[1];
    if (height <= 0 || width <= 0) {
        return;
    }
    if (width > 1 && vis.stride[1] == 0) {
        throw std::invalid_argument("of_io_mono_luma_full requires non-zero column stride");
    }
    const bool lut_u8 = srgb_lut.itemsize == 1 && !srgb_lut.is_float && !srgb_lut.is_signed;
    const bool lut_u16 = srgb_lut.itemsize == 2 && !srgb_lut.is_float && !srgb_lut.is_signed;
    const bool out_u8 = out.itemsize == 1 && !out.is_float && !out.is_signed;
    const bool out_u16 = out.itemsize == 2 && !out.is_float && !out.is_signed;
    if (!((lut_u8 && out_u8) || (lut_u16 && out_u16))) {
        throw std::invalid_argument("of_io_mono_luma_full supports matching uint8 or uint16 lut/out");
    }
    const float black = static_cast<float>(black_val);
    const float scale = static_cast<float>(exp_shift / std::max(1.0, white_val - black_val));
    const auto* vptr = static_cast<const std::uint16_t*>(vis.data);
    const int64_t sy = vis.stride[0];
    const int64_t sx = vis.stride[1];
    if (out_u8) {
        mono_luma_full_typed<std::uint8_t>(
            vptr, sy, sx, height, width, black, scale,
            static_cast<const std::uint8_t*>(srgb_lut.data),
            static_cast<std::uint8_t*>(out.data), num_threads);
    } else {
        mono_luma_full_typed<std::uint16_t>(
            vptr, sy, sx, height, width, black, scale,
            static_cast<const std::uint16_t*>(srgb_lut.data),
            static_cast<std::uint16_t*>(out.data), num_threads);
    }
}

namespace {

template <typename T>
void psd_build_layer_mask_typed(
        const T* winner, int64_t sy, int64_t sx,
        int64_t res_h, int64_t res_w, int64_t layer_idx, int64_t ox, int64_t oy,
        std::uint8_t* out, int64_t fh, int64_t fw, int num_threads) {
    const int64_t in_h = std::max<int64_t>(0, std::min(fh, res_h - oy));
    const int64_t in_w = std::max<int64_t>(0, std::min(fw, res_w - ox));
    const int64_t band = std::max<int64_t>(1, 65536 / std::max<int64_t>(1, fw));
    auto run = [&](int64_t y0, int64_t y1) {
        for (int64_t y = y0; y < y1; ++y) {
            std::uint8_t* row = out + y * fw;
            if (y >= in_h) {
                std::fill(row, row + fw, std::uint8_t(0));
                continue;
            }
            const T* src = winner + (oy + y) * sy + ox * sx;
            if (sx == 1) {
                for (int64_t x = 0; x < in_w; ++x) {
                    row[x] = static_cast<int64_t>(src[x]) == layer_idx
                            ? std::uint8_t(255) : std::uint8_t(0);
                }
            } else {
                for (int64_t x = 0; x < in_w; ++x) {
                    row[x] = static_cast<int64_t>(src[x * sx]) == layer_idx
                            ? std::uint8_t(255) : std::uint8_t(0);
                }
            }
            if (in_w < fw) {
                std::fill(row + in_w, row + fw, std::uint8_t(0));
            }
        }
    };
    if (num_threads == 1 || fh * fw < 65536) {
        run(0, fh);
    } else {
        openfocus::parallel_bands(fh, band, num_threads, run);
    }
}

}  // namespace

void psd_build_layer_mask(const ArrayView& winner_map, int32_t layer_idx,
                          int32_t ox, int32_t oy, const ArrayView& out_mask,
                          int num_threads) {
    if (winner_map.ndim != 2 || out_mask.ndim != 2) {
        throw std::invalid_argument("of_io_psd_build_layer_mask expects 2-D arrays");
    }
    if (ox < 0 || oy < 0) {
        throw std::invalid_argument("of_io_psd_build_layer_mask requires non-negative offsets");
    }
    if (out_mask.itemsize != 1 || out_mask.is_float || out_mask.is_signed) {
        throw std::invalid_argument("of_io_psd_build_layer_mask expects uint8 out_mask");
    }
    const int64_t res_h = winner_map.shape[0];
    const int64_t res_w = winner_map.shape[1];
    const int64_t fh = out_mask.shape[0];
    const int64_t fw = out_mask.shape[1];
    if (fw > 1 && out_mask.stride[1] != 1) {
        throw std::invalid_argument("of_io_psd_build_layer_mask requires C-contiguous out_mask");
    }
    if (fh > 1 && out_mask.stride[0] != fw) {
        throw std::invalid_argument("of_io_psd_build_layer_mask requires C-contiguous out_mask");
    }
    if (res_w > 1 && winner_map.stride[1] == 0) {
        throw std::invalid_argument("of_io_psd_build_layer_mask requires non-zero winner column stride");
    }
    if (winner_map.is_float) {
        throw std::invalid_argument("of_io_psd_build_layer_mask expects integer winner_map");
    }
    const bool u8 = winner_map.itemsize == 1 && !winner_map.is_signed;
    const bool u16 = winner_map.itemsize == 2 && !winner_map.is_signed;
    const bool i16 = winner_map.itemsize == 2 && winner_map.is_signed;
    const bool i32 = winner_map.itemsize == 4 && winner_map.is_signed;
    if (!(u8 || u16 || i16 || i32)) {
        throw std::invalid_argument("of_io_psd_build_layer_mask unsupported winner_map dtype");
    }
    if (fh <= 0 || fw <= 0) {
        return;
    }
    const int64_t layer = static_cast<int64_t>(layer_idx);
    const int64_t sy = winner_map.stride[0];
    const int64_t sx = winner_map.stride[1];
    auto* out = static_cast<std::uint8_t*>(out_mask.data);
    if (u8) {
        psd_build_layer_mask_typed<std::uint8_t>(
            static_cast<const std::uint8_t*>(winner_map.data), sy, sx,
            res_h, res_w, layer, ox, oy, out, fh, fw, num_threads);
    } else if (u16) {
        psd_build_layer_mask_typed<std::uint16_t>(
            static_cast<const std::uint16_t*>(winner_map.data), sy, sx,
            res_h, res_w, layer, ox, oy, out, fh, fw, num_threads);
    } else if (i16) {
        psd_build_layer_mask_typed<std::int16_t>(
            static_cast<const std::int16_t*>(winner_map.data), sy, sx,
            res_h, res_w, layer, ox, oy, out, fh, fw, num_threads);
    } else {
        psd_build_layer_mask_typed<std::int32_t>(
            static_cast<const std::int32_t*>(winner_map.data), sy, sx,
            res_h, res_w, layer, ox, oy, out, fh, fw, num_threads);
    }
}

}  // namespace openfocus::io
