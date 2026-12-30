#include "compositing_kernels.hpp"

#include "thread_pool.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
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

int32_t of_mask_rasterize_tile_u8(int32_t left, int32_t top, int32_t right, int32_t bottom, const double* source_3x3, const double* clip_mats, const int32_t* clip_dims, int32_t n_clips, const double* seg_geom, const int32_t* seg_boxes, const uint8_t* seg_erase, int32_t n_segs, uint8_t* out_painted, int32_t threads) {
    if (right < left || bottom < top || n_clips < 0 || n_segs < 0) return -1;
    const int64_t th64 = static_cast<int64_t>(bottom) - static_cast<int64_t>(top);
    const int64_t tw64 = static_cast<int64_t>(right) - static_cast<int64_t>(left);
    if (th64 > std::numeric_limits<int32_t>::max() || tw64 > std::numeric_limits<int32_t>::max()) return -1;
    const int32_t th = static_cast<int32_t>(th64), tw = static_cast<int32_t>(tw64);
    if (!th || !tw) return 0;
    if (!source_3x3 || !out_painted) return -1;
    if (n_clips > 0 && (!clip_mats || !clip_dims)) return -1;
    if (n_segs > 0 && (!seg_geom || !seg_boxes || !seg_erase)) return -1;

    struct MaskClip {
        double a, b, c, d, e, f, g, h, i;
        int32_t width, height;
        bool projective;
    };
    struct MaskSegment {
        double px, py, dx, dy;
        double length, kx, ky, inv_len, inv_rx, inv_ry;
        int32_t x0, y0, x1, y1;
        uint8_t erase;
    };

    std::vector<MaskClip> clips(static_cast<size_t>(n_clips));
    for (int32_t k = 0; k < n_clips; ++k) {
        const double* m = clip_mats + static_cast<size_t>(k) * 9;
        MaskClip& clip = clips[static_cast<size_t>(k)];
        clip.a = m[0]; clip.b = m[1]; clip.c = m[2];
        clip.d = m[3]; clip.e = m[4]; clip.f = m[5];
        clip.g = m[6]; clip.h = m[7]; clip.i = m[8];
        clip.width = clip_dims[static_cast<size_t>(k) * 2];
        clip.height = clip_dims[static_cast<size_t>(k) * 2 + 1];
        clip.projective = (clip.g != 0.0 || clip.h != 0.0 || clip.i != 1.0);
    }

    std::vector<MaskSegment> segments(static_cast<size_t>(n_segs));
    for (int32_t k = 0; k < n_segs; ++k) {
        const double* g = seg_geom + static_cast<size_t>(k) * 6;
        const int32_t* box = seg_boxes + static_cast<size_t>(k) * 4;
        MaskSegment& segment = segments[static_cast<size_t>(k)];
        const double px = g[0], py = g[1], ex = g[2], ey = g[3];
        const double crx = g[4], cry = g[5];
        const double dx = ex - px, dy = ey - py;
        const double radius = std::min(crx, cry);
        const double sx = radius / crx, sy = radius / cry;
        const double ux = dx * sx, uy = dy * sy;
        const double length = std::hypot(ux, uy);
        segment.px = px; segment.py = py; segment.dx = dx; segment.dy = dy;
        segment.length = length;
        segment.kx = length > 0.0 ? sx * (ux / length) : 0.0;
        segment.ky = length > 0.0 ? sy * (uy / length) : 0.0;
        segment.inv_len = length > 0.0 ? 1.0 / length : 0.0;
        segment.inv_rx = 1.0 / crx;
        segment.inv_ry = 1.0 / cry;
        segment.x0 = box[0]; segment.y0 = box[1]; segment.x1 = box[2]; segment.y1 = box[3];
        segment.erase = seg_erase[k] ? 1u : 0u;
    }

    const double a = source_3x3[0], b = source_3x3[1], c = source_3x3[2];
    const double d = source_3x3[3], e = source_3x3[4], f = source_3x3[5];
    const double g = source_3x3[6], h = source_3x3[7], i = source_3x3[8];
    const bool source_projective = (g != 0.0 || h != 0.0 || i != 1.0);

    auto rows = [&](int64_t y0, int64_t y1) {
        for (int64_t row = y0; row < y1; ++row) {
            const int32_t py_coord = top + static_cast<int32_t>(row);
            const double py_value = static_cast<double>(py_coord);
            uint8_t* out_row = out_painted + static_cast<size_t>(row) * static_cast<size_t>(tw);
            for (int32_t cx = 0; cx < tw; ++cx) {
                const int32_t px_coord = left + cx;
                const double px_value = static_cast<double>(px_coord);
                double u = a * px_value + b * py_value + c;
                double v = d * px_value + e * py_value + f;
                if (source_projective) {
                    const double w = g * px_value + h * py_value + i;
                    u /= w;
                    v /= w;
                }
                bool valid = (u >= 0.0 && v >= 0.0 && u <= 1.0 && v <= 1.0);
                if (valid) {
                    for (int32_t k = 0; k < n_clips; ++k) {
                        const MaskClip& clip = clips[static_cast<size_t>(k)];
                        double cu = clip.a * px_value + clip.b * py_value + clip.c;
                        double cv = clip.d * px_value + clip.e * py_value + clip.f;
                        if (clip.projective) {
                            const double cw = clip.g * px_value + clip.h * py_value + clip.i;
                            cu /= cw;
                            cv /= cw;
                        }
                        if (!(cu >= -0.5 && cv >= -0.5 && cu <= clip.width - 0.5 && cv <= clip.height - 0.5)) {
                            valid = false;
                            break;
                        }
                    }
                }
                if (!valid) {
                    out_row[cx] = 0u;
                    continue;
                }
                uint8_t val = 0u;
                for (int32_t k = 0; k < n_segs; ++k) {
                    const MaskSegment& segment = segments[static_cast<size_t>(k)];
                    if (py_coord < segment.y0 || py_coord >= segment.y1 || px_coord < segment.x0 || px_coord >= segment.x1) continue;
                    double rx_d = u - segment.px;
                    double ry_d = v - segment.py;
                    if (segment.length > 0.0) {
                        const double frac = std::clamp(rx_d * segment.kx + ry_d * segment.ky, 0.0, segment.length) * segment.inv_len;
                        rx_d -= frac * segment.dx;
                        ry_d -= frac * segment.dy;
                    }
                    if (std::hypot(rx_d * segment.inv_rx, ry_d * segment.inv_ry) <= 1.0) {
                        val = segment.erase ? 0u : 1u;
                    }
                }
                out_row[cx] = val;
            }
        }
    };
    if (static_cast<int64_t>(th) * static_cast<int64_t>(tw) >= kThreshold) parallel_bands(th, kBand, threads, rows);
    else rows(0, th);
    return 0;
}
}  // namespace openfocus
