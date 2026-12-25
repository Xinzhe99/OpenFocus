#include "compositing_kernels.hpp"

#include "thread_pool.hpp"

#include <algorithm>
#include <cmath>
#include <type_traits>
#include <vector>

namespace openfocus {
namespace {
constexpr int64_t kThreshold = 16384;
constexpr int64_t kBand = 64;

template <typename T> T quantize(float v, float maximum);
template <> uint8_t quantize<uint8_t>(float v, float) { return static_cast<uint8_t>(std::clamp(std::nearbyintf(v), 0.0f, 255.0f)); }
template <> uint16_t quantize<uint16_t>(float v, float) { return static_cast<uint16_t>(std::clamp(std::nearbyintf(v), 0.0f, 65535.0f)); }
template <> float quantize<float>(float v, float maximum) { return std::clamp(v, 0.0f, maximum); }

template <typename T>
int32_t blend(void* raw, int64_t stride, const uint8_t* ring, int64_t rs, const uint8_t* fill, int64_t fs, int32_t h, int32_t w, int32_t ch, float opacity, float maximum, bool white, int threads) {
    auto* base = static_cast<T*>(raw);
    const float edge = white ? 0.0f : maximum, ink = white ? maximum : 0.0f;
    const float op = opacity / 255.0f;
    auto rows = [&](int64_t y0, int64_t y1) {
        for (int64_t y = y0; y < y1; ++y) for (int32_t x = 0; x < w; ++x) {
            const uint8_t r = ring[y * rs + x], f = fill[y * fs + x];
            if (!r && !f) continue;
            T* px = base + y * stride + static_cast<int64_t>(x) * ch;
            if (ch == 4 && !(static_cast<float>(px[3]) > 0.0f)) continue;
            const float ra = static_cast<float>(r) * op, fa = static_cast<float>(f) * op;
            for (int c = 0; c < (ch == 4 ? 3 : ch); ++c) {
                float v = static_cast<float>(px[c]); v *= 1.0f - ra; v += edge * ra; v *= 1.0f - fa; v += ink * fa;
                px[c] = quantize<T>(v, maximum);
            }
        }
    };
    if (static_cast<int64_t>(h) * w >= kThreshold) parallel_bands(h, kBand, threads, rows); else rows(0, h);
    return 0;
}

int reflect101(int p, int n) {
    if (n <= 1) return 0;
    while (p < 0 || p >= n) p = p < 0 ? -p : 2 * n - p - 2;
    return p;
}

template <typename T>
int32_t unsharp(const T* src, T* dst, int32_t h, int32_t w, int32_t ch, float amount, int threads) {
    const int color = ch == 4 ? 3 : ch;
    constexpr int R = std::is_same<T, uint8_t>::value ? 3 : 4;
    constexpr int K = 2 * R + 1;
    double weights[K], sum = 0.0;
    for (int d = -R; d <= R; ++d) { weights[d + R] = std::exp(-static_cast<double>(d * d) / 2.0); sum += weights[d + R]; }
    for (double& q : weights) q /= sum;
    constexpr int band_rows = 64;
    const double alpha_w = 1.0 + static_cast<double>(amount);
    const double beta_w = -static_cast<double>(amount);
    auto rows = [&](int64_t y0, int64_t y1) {
        const int32_t begin = static_cast<int32_t>(y0), end = static_cast<int32_t>(y1);
        const int32_t scratch_rows = end - begin + 2 * R;
        std::vector<double> scratch(static_cast<size_t>(scratch_rows) * w * color);
        for (int32_t ry = 0; ry < scratch_rows; ++ry) {
            const int32_t iy = reflect101(begin + ry - R, h);
            const T* srow = src + static_cast<int64_t>(iy) * w * ch;
            double* drow = scratch.data() + static_cast<size_t>(ry) * w * color;
            const int32_t x_lo = std::min(w, R), x_hi = std::max(x_lo, w - R);
            for (int32_t x = 0; x < x_lo; ++x) for (int c = 0; c < color; ++c) {
                double v = 0.0;
                for (int d = -R; d <= R; ++d) v += static_cast<double>(srow[static_cast<int64_t>(reflect101(x + d, w)) * ch + c]) * weights[d + R];
                drow[static_cast<size_t>(x) * color + c] = v;
            }
            for (int32_t x = x_lo; x < x_hi; ++x) {
                const T* sp = srow + static_cast<int64_t>(x) * ch;
                for (int c = 0; c < color; ++c) {
                    double v = 0.0;
                    for (int d = -R; d <= R; ++d) v += static_cast<double>(sp[static_cast<int64_t>(d) * ch + c]) * weights[d + R];
                    drow[static_cast<size_t>(x) * color + c] = v;
                }
            }
            for (int32_t x = x_hi; x < w; ++x) for (int c = 0; c < color; ++c) {
                double v = 0.0;
                for (int d = -R; d <= R; ++d) v += static_cast<double>(srow[static_cast<int64_t>(reflect101(x + d, w)) * ch + c]) * weights[d + R];
                drow[static_cast<size_t>(x) * color + c] = v;
            }
        }
        for (int32_t y = begin; y < end; ++y) {
            T* out = dst + static_cast<int64_t>(y) * w * ch;
            const T* in = src + static_cast<int64_t>(y) * w * ch;
            const int sr = y - begin + R;
            for (int32_t x = 0; x < w; ++x) {
                const size_t si = static_cast<size_t>(x) * color;
                const int64_t pi = static_cast<int64_t>(x) * ch;
                for (int c = 0; c < color; ++c) {
                    double blur = 0.0;
                    for (int d = -R; d <= R; ++d) {
                        blur += scratch[(static_cast<size_t>(sr + d) * w) * color + si + c] * weights[d + R];
                    }
                    const double val = static_cast<double>(in[pi + c]) * alpha_w + blur * beta_w;
                    if constexpr (std::is_same<T, float>::value) out[pi + c] = static_cast<float>(val);
                    else out[pi + c] = quantize<T>(static_cast<float>(val), std::is_same<T, uint8_t>::value ? 255.0f : 65535.0f);
                }
                if (ch == 4) out[pi + 3] = in[pi + 3];
            }
        }
    };
    parallel_bands(h, band_rows, threads, rows);
    return 0;
}
}  // namespace

int32_t of_watermark_blend_patch(void* base, int64_t stride, const uint8_t* ring, int64_t rs, const uint8_t* fill, int64_t fs, int32_t h, int32_t w, int32_t ch, int32_t kind, float opacity, float maximum, bool white, int32_t threads) {
    if (h < 0 || w < 0 || (ch != 1 && ch != 3 && ch != 4) || kind < 0 || kind > 2 || stride < static_cast<int64_t>(w) * ch || rs < w || fs < w || !std::isfinite(opacity) || !std::isfinite(maximum) || maximum < 0) return -1;
    if (!h || !w) return 0; if (!base || !ring || !fill) return -1;
    if (kind == 0) return blend<uint8_t>(base, stride, ring, rs, fill, fs, h, w, ch, opacity, maximum, white, threads);
    if (kind == 1) return blend<uint16_t>(base, stride, ring, rs, fill, fs, h, w, ch, opacity, maximum, white, threads);
    return blend<float>(base, stride, ring, rs, fill, fs, h, w, ch, opacity, maximum, white, threads);
}

int32_t of_composite_checkerboard_alpha(const uint8_t* src, int64_t ss, const uint8_t* alpha, int64_t as, uint8_t* dst, int32_t h, int32_t w, int32_t ch, double ox, double oy, double sx, double sy, int32_t threads) {
    if (h < 0 || w < 0 || (ch != 3 && ch != 4) || (ch == 3 && !alpha) || ss < static_cast<int64_t>(w) * ch || (ch == 3 && as < w) || !std::isfinite(ox) || !std::isfinite(oy) || !std::isfinite(sx) || !std::isfinite(sy)) return -1;
    if (!h || !w) return 0; if (!src || !dst) return -1;
    auto rows = [&](int64_t y0, int64_t y1) { for (int64_t y = y0; y < y1; ++y) for (int32_t x = 0; x < w; ++x) {
        const int64_t rb = static_cast<int64_t>(std::floor((oy + y * sy) / 12.0)) & 1, cb = static_cast<int64_t>(std::floor((ox + x * sx) / 12.0)) & 1;
        const uint32_t cov = ch == 4 ? src[y * ss + static_cast<int64_t>(x) * 4 + 3] : alpha[y * as + x];
        const uint32_t bg = ((static_cast<uint32_t>(rb ^ cb) * 48u + 160u) * (255u - cov) + 127u);
        for (int c = 0; c < 3; ++c) dst[(y * w + x) * 3 + c] = static_cast<uint8_t>((static_cast<uint32_t>(src[y * ss + static_cast<int64_t>(x) * ch + c]) * cov + bg) / 255u);
    }};
    parallel_bands(h, kBand, threads, rows); return 0;
}

int32_t of_unsharp_mask_sigma1(const void* src, void* dst, int32_t h, int32_t w, int32_t ch, int32_t kind, float amount, int32_t threads) {
    if (h < 0 || w < 0 || (ch != 1 && ch != 3 && ch != 4) || kind < 0 || kind > 2 || !std::isfinite(amount)) return -1;
    if (!h || !w) return 0; if (!src || !dst) return -1;
    if (kind == 0) return unsharp<uint8_t>(static_cast<const uint8_t*>(src), static_cast<uint8_t*>(dst), h, w, ch, amount, threads);
    if (kind == 1) return unsharp<uint16_t>(static_cast<const uint16_t*>(src), static_cast<uint16_t*>(dst), h, w, ch, amount, threads);
    return unsharp<float>(static_cast<const float*>(src), static_cast<float*>(dst), h, w, ch, amount, threads);
}
}  // namespace openfocus
