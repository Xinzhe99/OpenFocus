#include "native_ecc_align.hpp"

#include "ecc_solver.hpp"
#include "native_exposure.hpp"
#include "thread_pool.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <vector>

namespace openfocus {
namespace native_align {
namespace {

constexpr double kPi = 3.14159265358979323846;
constexpr int kLanczosPhases = 32;
constexpr int kLanczosTaps = 8;
constexpr int64_t kMaxEccWorkDim = 1024;
constexpr int kEccMaxIter = 50;
constexpr double kEccEps = 1e-4;

void set_identity(double M[9]) noexcept {
    M[0] = 1.0; M[1] = 0.0; M[2] = 0.0;
    M[3] = 0.0; M[4] = 1.0; M[5] = 0.0;
    M[6] = 0.0; M[7] = 0.0; M[8] = 1.0;
}

void mat3_mul(const double A[9], const double B[9], double C[9]) noexcept {
    double out[9];
    for (int r = 0; r < 3; ++r) {
        const double a0 = A[r * 3 + 0];
        const double a1 = A[r * 3 + 1];
        const double a2 = A[r * 3 + 2];
        out[r * 3 + 0] = a0 * B[0] + a1 * B[3] + a2 * B[6];
        out[r * 3 + 1] = a0 * B[1] + a1 * B[4] + a2 * B[7];
        out[r * 3 + 2] = a0 * B[2] + a1 * B[5] + a2 * B[8];
    }
    if (std::abs(out[8]) > 1e-12 && std::isfinite(out[8])) {
        const double inv = 1.0 / out[8];
        for (int k = 0; k < 9; ++k) {
            out[k] *= inv;
        }
        out[8] = 1.0;
    }
    std::memcpy(C, out, sizeof(out));
}

bool mat3_inv(const double M[9], double inv_out[9]) noexcept {
    const double a = M[0], b = M[1], c = M[2];
    const double d = M[3], e = M[4], f = M[5];
    const double g = M[6], h = M[7], i = M[8];
    const double c00 = e * i - f * h;
    const double c01 = -(d * i - f * g);
    const double c02 = d * h - e * g;
    const double det = a * c00 + b * c01 + c * c02;
    if (!std::isfinite(det) || std::abs(det) <= 1e-15) {
        return false;
    }
    const double inv_det = 1.0 / det;
    inv_out[0] = c00 * inv_det;
    inv_out[1] = (-(b * i - c * h)) * inv_det;
    inv_out[2] = (b * f - c * e) * inv_det;
    inv_out[3] = c01 * inv_det;
    inv_out[4] = (a * i - c * g) * inv_det;
    inv_out[5] = (-(a * f - c * d)) * inv_det;
    inv_out[6] = c02 * inv_det;
    inv_out[7] = (-(a * h - b * g)) * inv_det;
    inv_out[8] = (a * e - b * d) * inv_det;
    for (int k = 0; k < 9; ++k) {
        if (!std::isfinite(inv_out[k])) {
            return false;
        }
    }
    return true;
}

double lanczos4_1d(double d) noexcept {
    d = std::abs(d);
    if (d < 1e-12) {
        return 1.0;
    }
    if (d >= 4.0) {
        return 0.0;
    }
    const double pi_d = kPi * d;
    return (std::sin(pi_d) / pi_d) * (std::sin(pi_d * 0.25) / (pi_d * 0.25));
}

void build_lanczos4_1d_taps(double taps[kLanczosPhases][kLanczosTaps]) noexcept {
    for (int p = 0; p < kLanczosPhases; ++p) {
        const double x = static_cast<double>(p) / static_cast<double>(kLanczosPhases);
        double sum = 0.0;
        for (int k = 0; k < kLanczosTaps; ++k) {
            const double w = lanczos4_1d(static_cast<double>(k - 3) - x);
            taps[p][k] = w;
            sum += w;
        }
        const double inv = (sum != 0.0) ? (1.0 / sum) : 1.0;
        for (int k = 0; k < kLanczosTaps; ++k) {
            taps[p][k] *= inv;
        }
    }
}

const std::vector<float>& lanczos4_table_f32() {
    static const std::vector<float> table = []() {
        double taps[kLanczosPhases][kLanczosTaps];
        build_lanczos4_1d_taps(taps);
        std::vector<float> out(static_cast<size_t>(kLanczosPhases * kLanczosPhases * 64), 0.0f);
        for (int py = 0; py < kLanczosPhases; ++py) {
            for (int px = 0; px < kLanczosPhases; ++px) {
                float* dst = out.data() + static_cast<size_t>(py * kLanczosPhases + px) * 64u;
                for (int r = 0; r < 8; ++r) {
                    for (int c = 0; c < 8; ++c) {
                        dst[r * 8 + c] = static_cast<float>(taps[py][r] * taps[px][c]);
                    }
                }
            }
        }
        return out;
    }();
    return table;
}

const std::vector<int16_t>& lanczos4_table_q15() {
    static const std::vector<int16_t> table = []() {
        const auto& f32 = lanczos4_table_f32();
        std::vector<int16_t> out(f32.size(), 0);
        constexpr int kCenterIdx[4] = {27, 28, 35, 36};
        for (size_t phase = 0; phase < static_cast<size_t>(kLanczosPhases * kLanczosPhases); ++phase) {
            const float* src = f32.data() + phase * 64u;
            int16_t* dst = out.data() + phase * 64u;
            int sum = 0;
            for (int i = 0; i < 64; ++i) {
                const int q = std::clamp(
                    static_cast<int>(std::nearbyint(static_cast<double>(src[i]) * 32768.0)),
                    -32768, 32767);
                dst[i] = static_cast<int16_t>(q);
                sum += q;
            }
            const int delta = 32768 - sum;
            if (delta != 0) {
                int best = kCenterIdx[0];
                for (int j = 1; j < 4; ++j) {
                    const int idx = kCenterIdx[j];
                    if ((delta > 0 && dst[idx] > dst[best])
                            || (delta < 0 && dst[idx] < dst[best])) {
                        best = idx;
                    }
                }
                const int adjusted = std::clamp(static_cast<int>(dst[best]) + delta, -32768, 32767);
                dst[best] = static_cast<int16_t>(adjusted);
            }
        }
        return out;
    }();
    return table;
}

struct GrayPyramid {
    std::vector<std::vector<float>> storage;
    std::vector<GrayView> views;

    bool empty() const noexcept { return views.empty(); }
};

void rgb_to_work_gray_f32(
    const uint8_t* raw,
    int itemsize,
    int64_t src_h,
    int64_t src_w,
    int dst_h,
    int dst_w,
    int n_threads,
    std::vector<float>& out
) {
    out.resize(static_cast<size_t>(dst_h) * static_cast<size_t>(dst_w));
    const float inv_scale = (itemsize == 1) ? (1.0f / 255.0f) : (1.0f / 65535.0f);
    const bool same_size = (src_h == static_cast<int64_t>(dst_h) && src_w == static_cast<int64_t>(dst_w));

    auto run_rows = [&](int64_t y_start, int64_t y_stop) {
        if (same_size) {
            if (itemsize == 1) {
                for (int64_t y = y_start; y < y_stop; ++y) {
                    const uint8_t* srow = raw + static_cast<size_t>(y * src_w) * 3u;
                    float* drow = out.data() + static_cast<size_t>(y) * static_cast<size_t>(dst_w);
                    for (int64_t x = 0; x < src_w; ++x) {
                        const float r = static_cast<float>(srow[x * 3 + 0]);
                        const float g = static_cast<float>(srow[x * 3 + 1]);
                        const float b = static_cast<float>(srow[x * 3 + 2]);
                        drow[x] = (0.299f * r + 0.587f * g + 0.114f * b) * inv_scale;
                    }
                }
            } else {
                const uint16_t* raw16 = reinterpret_cast<const uint16_t*>(raw);
                for (int64_t y = y_start; y < y_stop; ++y) {
                    const uint16_t* srow = raw16 + static_cast<size_t>(y * src_w) * 3u;
                    float* drow = out.data() + static_cast<size_t>(y) * static_cast<size_t>(dst_w);
                    for (int64_t x = 0; x < src_w; ++x) {
                        const float r = static_cast<float>(srow[x * 3 + 0]);
                        const float g = static_cast<float>(srow[x * 3 + 1]);
                        const float b = static_cast<float>(srow[x * 3 + 2]);
                        drow[x] = (0.299f * r + 0.587f * g + 0.114f * b) * inv_scale;
                    }
                }
            }
            return;
        }

        const double scale_y = static_cast<double>(src_h) / static_cast<double>(dst_h);
        const double scale_x = static_cast<double>(src_w) / static_cast<double>(dst_w);
        const uint16_t* raw16 = (itemsize == 2) ? reinterpret_cast<const uint16_t*>(raw) : nullptr;
        for (int64_t dy = y_start; dy < y_stop; ++dy) {
            const double sy0 = static_cast<double>(dy) * scale_y;
            const double sy1 = static_cast<double>(dy + 1) * scale_y;
            const int64_t iy0 = std::clamp<int64_t>(static_cast<int64_t>(std::floor(sy0)), 0, src_h - 1);
            const int64_t iy1 = std::clamp<int64_t>(static_cast<int64_t>(std::ceil(sy1)), iy0 + 1, src_h);
            float* drow = out.data() + static_cast<size_t>(dy) * static_cast<size_t>(dst_w);

            for (int dx = 0; dx < dst_w; ++dx) {
                const double sx0 = static_cast<double>(dx) * scale_x;
                const double sx1 = static_cast<double>(dx + 1) * scale_x;
                const int64_t ix0 = std::clamp<int64_t>(static_cast<int64_t>(std::floor(sx0)), 0, src_w - 1);
                const int64_t ix1 = std::clamp<int64_t>(static_cast<int64_t>(std::ceil(sx1)), ix0 + 1, src_w);
                double acc = 0.0;
                double wsum = 0.0;
                for (int64_t sy = iy0; sy < iy1; ++sy) {
                    const double wy = std::min(sy1, static_cast<double>(sy + 1))
                        - std::max(sy0, static_cast<double>(sy));
                    if (wy <= 0.0) {
                        continue;
                    }
                    const size_t row_off = static_cast<size_t>(sy * src_w) * 3u;
                    for (int64_t sx = ix0; sx < ix1; ++sx) {
                        const double wx = std::min(sx1, static_cast<double>(sx + 1))
                            - std::max(sx0, static_cast<double>(sx));
                        if (wx <= 0.0) {
                            continue;
                        }
                        const double w = wx * wy;
                        double luma = 0.0;
                        if (itemsize == 1) {
                            const uint8_t* p = raw + row_off + static_cast<size_t>(sx) * 3u;
                            luma = 0.299 * p[0] + 0.587 * p[1] + 0.114 * p[2];
                        } else {
                            const uint16_t* p = raw16 + row_off + static_cast<size_t>(sx) * 3u;
                            luma = 0.299 * p[0] + 0.587 * p[1] + 0.114 * p[2];
                        }
                        acc += luma * w;
                        wsum += w;
                    }
                }
                drow[dx] = (wsum > 0.0)
                    ? static_cast<float>((acc / wsum) * static_cast<double>(inv_scale))
                    : 0.0f;
            }
        }
    };

    const int threads = std::max(1, n_threads);
    if (threads > 1 && dst_h >= 64 && src_h * src_w >= 262144) {
        const int64_t band = std::max<int64_t>(16, (dst_h + threads * 2 - 1) / (threads * 2));
        openfocus::parallel_for(dst_h, band, threads, run_rows);
    } else {
        run_rows(0, dst_h);
    }
}

inline int reflect101(int idx, int len) noexcept {
    if (len <= 1) {
        return 0;
    }
    while (idx < 0 || idx >= len) {
        if (idx < 0) {
            idx = -idx;
        }
        if (idx >= len) {
            idx = 2 * len - 2 - idx;
        }
    }
    return idx;
}

void gaussian_blur5_f32(std::vector<float>& img, int h, int w) {
    if (h <= 0 || w <= 0) {
        return;
    }
    std::vector<float> tmp(static_cast<size_t>(h) * static_cast<size_t>(w), 0.0f);
    // Horizontal pass: [1, 4, 6, 4, 1] / 16
    for (int y = 0; y < h; ++y) {
        const float* srow = img.data() + static_cast<size_t>(y) * static_cast<size_t>(w);
        float* drow = tmp.data() + static_cast<size_t>(y) * static_cast<size_t>(w);
        for (int x = 0; x < w; ++x) {
            const float v0 = srow[reflect101(x - 2, w)];
            const float v1 = srow[reflect101(x - 1, w)];
            const float v2 = srow[x];
            const float v3 = srow[reflect101(x + 1, w)];
            const float v4 = srow[reflect101(x + 2, w)];
            drow[x] = (v0 + 4.0f * (v1 + v3) + 6.0f * v2 + v4) * (1.0f / 16.0f);
        }
    }
    // Vertical pass: [1, 4, 6, 4, 1] / 16
    for (int y = 0; y < h; ++y) {
        const float* r0 = tmp.data() + static_cast<size_t>(reflect101(y - 2, h)) * static_cast<size_t>(w);
        const float* r1 = tmp.data() + static_cast<size_t>(reflect101(y - 1, h)) * static_cast<size_t>(w);
        const float* r2 = tmp.data() + static_cast<size_t>(y) * static_cast<size_t>(w);
        const float* r3 = tmp.data() + static_cast<size_t>(reflect101(y + 1, h)) * static_cast<size_t>(w);
        const float* r4 = tmp.data() + static_cast<size_t>(reflect101(y + 2, h)) * static_cast<size_t>(w);
        float* drow = img.data() + static_cast<size_t>(y) * static_cast<size_t>(w);
        for (int x = 0; x < w; ++x) {
            drow[x] = (r0[x] + 4.0f * (r1[x] + r3[x]) + 6.0f * r2[x] + r4[x]) * (1.0f / 16.0f);
        }
    }
}

void area_downsample_f32(
    const float* src,
    int sh,
    int sw,
    int dh,
    int dw,
    std::vector<float>& dst
) {
    dst.resize(static_cast<size_t>(dh) * static_cast<size_t>(dw));
    const double scale_y = static_cast<double>(sh) / static_cast<double>(dh);
    const double scale_x = static_cast<double>(sw) / static_cast<double>(dw);
    for (int dy = 0; dy < dh; ++dy) {
        const double sy0 = static_cast<double>(dy) * scale_y;
        const double sy1 = static_cast<double>(dy + 1) * scale_y;
        const int iy0 = std::clamp(static_cast<int>(std::floor(sy0)), 0, sh - 1);
        const int iy1 = std::clamp(static_cast<int>(std::ceil(sy1)), iy0 + 1, sh);
        float* drow = dst.data() + static_cast<size_t>(dy) * static_cast<size_t>(dw);
        for (int dx = 0; dx < dw; ++dx) {
            const double sx0 = static_cast<double>(dx) * scale_x;
            const double sx1 = static_cast<double>(dx + 1) * scale_x;
            const int ix0 = std::clamp(static_cast<int>(std::floor(sx0)), 0, sw - 1);
            const int ix1 = std::clamp(static_cast<int>(std::ceil(sx1)), ix0 + 1, sw);
            double acc = 0.0;
            double wsum = 0.0;
            for (int sy = iy0; sy < iy1; ++sy) {
                const double wy = std::min(sy1, static_cast<double>(sy + 1))
                    - std::max(sy0, static_cast<double>(sy));
                if (wy <= 0.0) {
                    continue;
                }
                const float* srow = src + static_cast<size_t>(sy) * static_cast<size_t>(sw);
                for (int sx = ix0; sx < ix1; ++sx) {
                    const double wx = std::min(sx1, static_cast<double>(sx + 1))
                        - std::max(sx0, static_cast<double>(sx));
                    if (wx <= 0.0) {
                        continue;
                    }
                    const double w = wx * wy;
                    acc += static_cast<double>(srow[sx]) * w;
                    wsum += w;
                }
            }
            drow[dx] = (wsum > 0.0) ? static_cast<float>(acc / wsum) : 0.0f;
        }
    }
}

GrayPyramid build_gray_pyramid(
    const uint8_t* raw,
    int itemsize,
    int64_t src_h,
    int64_t src_w,
    int work_h,
    int work_w,
    int n_threads
) {
    GrayPyramid pyr;
    pyr.storage.reserve(4u);
    pyr.views.reserve(4u);

    std::vector<float> lvl0;
    rgb_to_work_gray_f32(raw, itemsize, src_h, src_w, work_h, work_w, n_threads, lvl0);
    gaussian_blur5_f32(lvl0, work_h, work_w);
    pyr.storage.push_back(std::move(lvl0));

    int ch = work_h;
    int cw = work_w;
    for (int step = 0; step < 3; ++step) {
        const int nh = (ch + 1) / 2;
        const int nw = (cw + 1) / 2;
        if (std::max(ch, cw) <= 192 || std::min(ch, cw) < 48 || std::min(nh, nw) < 24) {
            break;
        }
        std::vector<float> next_lvl;
        area_downsample_f32(pyr.storage.back().data(), ch, cw, nh, nw, next_lvl);
        pyr.storage.push_back(std::move(next_lvl));
        ch = nh;
        cw = nw;
    }

    int vh = work_h;
    int vw = work_w;
    for (size_t i = 0; i < pyr.storage.size(); ++i) {
        pyr.views.push_back(GrayView{pyr.storage[i].data(), vh, vw});
        vh = (vh + 1) / 2;
        vw = (vw + 1) / 2;
    }
    return pyr;
}

size_t next_pow2(size_t n) noexcept {
    size_t p = 1u;
    while (p < n) {
        p <<= 1u;
    }
    return p;
}

void fft_1d(std::complex<double>* data, size_t n, bool inverse) noexcept {
    for (size_t i = 1u, j = 0u; i < n; ++i) {
        size_t bit = n >> 1u;
        for (; (j & bit) != 0u; bit >>= 1u) {
            j ^= bit;
        }
        j ^= bit;
        if (i < j) {
            std::swap(data[i], data[j]);
        }
    }
    const double sign = inverse ? 1.0 : -1.0;
    for (size_t len = 2u; len <= n; len <<= 1u) {
        const double ang = sign * 2.0 * kPi / static_cast<double>(len);
        const std::complex<double> wlen(std::cos(ang), std::sin(ang));
        const size_t half = len >> 1u;
        for (size_t i = 0u; i < n; i += len) {
            std::complex<double> w(1.0, 0.0);
            for (size_t j = 0u; j < half; ++j) {
                const std::complex<double> u = data[i + j];
                const std::complex<double> v = data[i + j + half] * w;
                data[i + j] = u + v;
                data[i + j + half] = u - v;
                w *= wlen;
            }
        }
    }
    if (inverse) {
        const double inv_n = 1.0 / static_cast<double>(n);
        for (size_t i = 0u; i < n; ++i) {
            data[i] *= inv_n;
        }
    }
}

void fft_2d(std::vector<std::complex<double>>& grid, size_t h, size_t w, bool inverse) {
    for (size_t y = 0u; y < h; ++y) {
        fft_1d(grid.data() + y * w, w, inverse);
    }
    std::vector<std::complex<double>> col(h);
    for (size_t x = 0u; x < w; ++x) {
        for (size_t y = 0u; y < h; ++y) {
            col[y] = grid[y * w + x];
        }
        fft_1d(col.data(), h, inverse);
        for (size_t y = 0u; y < h; ++y) {
            grid[y * w + x] = col[y];
        }
    }
}

struct PhaseShift {
    double dx = 0.0;
    double dy = 0.0;
    double response = 0.0;
};

PhaseShift phase_correlate(const GrayView& tpl, const GrayView& src) {
    const int h = tpl.height;
    const int w = tpl.width;
    if (h < 8 || w < 8 || src.height != h || src.width != w) {
        return {};
    }

    double mean_t = 0.0;
    double mean_s = 0.0;
    const size_t count = static_cast<size_t>(h) * static_cast<size_t>(w);
    for (size_t i = 0u; i < count; ++i) {
        mean_t += static_cast<double>(tpl.data[i]);
        mean_s += static_cast<double>(src.data[i]);
    }
    mean_t /= static_cast<double>(count);
    mean_s /= static_cast<double>(count);

    std::vector<double> wy(static_cast<size_t>(h), 1.0);
    std::vector<double> wx(static_cast<size_t>(w), 1.0);
    if (h > 2) {
        for (int y = 0; y < h; ++y) {
            wy[static_cast<size_t>(y)] = 0.5 * (1.0 - std::cos(
                2.0 * kPi * static_cast<double>(y + 1) / static_cast<double>(h + 1)));
        }
    }
    if (w > 2) {
        for (int x = 0; x < w; ++x) {
            wx[static_cast<size_t>(x)] = 0.5 * (1.0 - std::cos(
                2.0 * kPi * static_cast<double>(x + 1) / static_cast<double>(w + 1)));
        }
    }

    const size_t ph = next_pow2(static_cast<size_t>(h));
    const size_t pw = next_pow2(static_cast<size_t>(w));
    std::vector<std::complex<double>> ft(ph * pw, std::complex<double>(0.0, 0.0));
    std::vector<std::complex<double>> fs(ph * pw, std::complex<double>(0.0, 0.0));

    for (int y = 0; y < h; ++y) {
        const double wyv = wy[static_cast<size_t>(y)];
        const float* trow = tpl.data + static_cast<size_t>(y) * static_cast<size_t>(w);
        const float* srow = src.data + static_cast<size_t>(y) * static_cast<size_t>(w);
        std::complex<double>* ft_row = ft.data() + static_cast<size_t>(y) * pw;
        std::complex<double>* fs_row = fs.data() + static_cast<size_t>(y) * pw;
        for (int x = 0; x < w; ++x) {
            const double win = wyv * wx[static_cast<size_t>(x)];
            ft_row[static_cast<size_t>(x)] = std::complex<double>((trow[x] - mean_t) * win, 0.0);
            fs_row[static_cast<size_t>(x)] = std::complex<double>((srow[x] - mean_s) * win, 0.0);
        }
    }

    fft_2d(ft, ph, pw, false);
    fft_2d(fs, ph, pw, false);

    for (size_t i = 0u; i < ph * pw; ++i) {
        const std::complex<double> prod = std::conj(ft[i]) * fs[i];
        const double mag = std::abs(prod);
        ft[i] = (mag > 1e-12) ? (prod / mag) : std::complex<double>(0.0, 0.0);
    }

    fft_2d(ft, ph, pw, true);

    size_t best_y = 0u;
    size_t best_x = 0u;
    double best_val = -std::numeric_limits<double>::infinity();
    for (size_t y = 0u; y < ph; ++y) {
        for (size_t x = 0u; x < pw; ++x) {
            const double v = ft[y * pw + x].real();
            if (v > best_val) {
                best_val = v;
                best_y = y;
                best_x = x;
            }
        }
    }
    if (!std::isfinite(best_val)) {
        return {};
    }

    const size_t ym = (best_y + ph - 1u) % ph;
    const size_t yp = (best_y + 1u) % ph;
    const size_t xm = (best_x + pw - 1u) % pw;
    const size_t xp = (best_x + 1u) % pw;
    const double c00 = ft[best_y * pw + best_x].real();
    const double cl = ft[best_y * pw + xm].real();
    const double cr = ft[best_y * pw + xp].real();
    const double cu = ft[ym * pw + best_x].real();
    const double cd = ft[yp * pw + best_x].real();

    const double denom_x = 2.0 * c00 - cl - cr;
    const double denom_y = 2.0 * c00 - cu - cd;
    double dx_s = (denom_x > 1e-12) ? (0.5 * (cr - cl) / denom_x) : 0.0;
    double dy_s = (denom_y > 1e-12) ? (0.5 * (cd - cu) / denom_y) : 0.0;
    if (!(dx_s >= -1.0 && dx_s <= 1.0)) {
        dx_s = 0.0;
    }
    if (!(dy_s >= -1.0 && dy_s <= 1.0)) {
        dy_s = 0.0;
    }

    const double raw_x = (best_x <= pw / 2u)
        ? static_cast<double>(best_x)
        : (static_cast<double>(best_x) - static_cast<double>(pw));
    const double raw_y = (best_y <= ph / 2u)
        ? static_cast<double>(best_y)
        : (static_cast<double>(best_y) - static_cast<double>(ph));
    return PhaseShift{raw_x + dx_s, raw_y + dy_s, best_val};
}

bool check_motion_bounds(const double W[9], int64_t height, int64_t width) noexcept {
    for (int k = 0; k < 9; ++k) {
        if (!std::isfinite(W[k])) {
            return false;
        }
    }
    if (std::abs(W[8]) <= 1e-6) {
        return false;
    }
    double M[9];
    const double inv22 = 1.0 / W[8];
    for (int k = 0; k < 9; ++k) {
        M[k] = W[k] * inv22;
    }
    double inv_m[9];
    if (!mat3_inv(M, inv_m)) {
        return false;
    }
    const double cx = static_cast<double>(width - 1) * 0.5;
    const double cy = static_cast<double>(height - 1) * 0.5;
    const double den = M[6] * cx + M[7] * cy + M[8];
    if (den <= 0.25 || den >= 4.0) {
        return false;
    }
    const double mx = (M[0] * cx + M[1] * cy + M[2]) / den;
    const double my = (M[3] * cx + M[4] * cy + M[5]) / den;
    const double dx = std::abs(mx - cx);
    const double dy = std::abs(my - cy);
    if (dx > 0.35 * static_cast<double>(width) || dy > 0.35 * static_cast<double>(height)) {
        return false;
    }
    const double det_ul = M[0] * M[4] - M[1] * M[3];
    if (!(det_ul > 0.5 && det_ul < 2.0)) {
        return false;
    }
    const double sx = std::hypot(M[0], M[3]);
    const double sy = std::hypot(M[1], M[4]);
    if (sx < 0.80 || sx > 1.25 || sy < 0.80 || sy > 1.25) {
        return false;
    }
    const double rot_deg = std::abs(std::atan2(M[3], M[0])) * (180.0 / kPi);
    if (rot_deg > 20.0) {
        return false;
    }
    return true;
}

void scale_matrix_to_full(
    const double W_work[9],
    double sx,
    double sy,
    double W_full[9]
) noexcept {
    W_full[0] = W_work[0];
    W_full[1] = W_work[1] * (sy / sx);
    W_full[2] = W_work[2] / sx;
    W_full[3] = W_work[3] * (sx / sy);
    W_full[4] = W_work[4];
    W_full[5] = W_work[5] / sy;
    W_full[6] = W_work[6] * sx;
    W_full[7] = W_work[7] * sy;
    W_full[8] = W_work[8];
    if (std::abs(W_full[8]) > 1e-12 && std::isfinite(W_full[8])) {
        const double inv = 1.0 / W_full[8];
        for (int k = 0; k < 9; ++k) {
            W_full[k] *= inv;
        }
        W_full[8] = 1.0;
    }
}

bool solve_pair_ecc(
    const GrayPyramid& tpl_pyr,
    const GrayPyramid& src_pyr,
    int64_t full_h,
    int64_t full_w,
    int n_threads,
    double out_W_full[9],
    double& out_cc
) {
    set_identity(out_W_full);
    out_cc = -2.0;

    if (tpl_pyr.empty() || tpl_pyr.views.size() != src_pyr.views.size()) {
        return false;
    }
    const GrayView& t0 = tpl_pyr.views[0];
    const GrayView& s0 = src_pyr.views[0];
    if (std::min(t0.height, t0.width) < 16) {
        return false;
    }

    const IdenticalStatsResult stats = openfocus::ecc_check_identical_and_stats_cpp(t0, s0, n_threads);
    if (!stats.is_finite || !stats.is_nonflat) {
        return false;
    }
    if (stats.is_identical) {
        out_cc = 1.0;
        return true;
    }

    const GrayView& tc = tpl_pyr.views.back();
    const GrayView& sc = src_pyr.views.back();
    const int hc = tc.height;
    const int wc = tc.width;

    double W_init[9];
    set_identity(W_init);
    auto [best_rho_c, valid_id] = openfocus::ecc_eval_rho_warped_cpp(
        tc, sc, W_init, 1, hc - 1, 1, wc - 1, true);
    if (valid_id == 0 || !std::isfinite(best_rho_c)) {
        best_rho_c = -2.0;
    }

    if (best_rho_c < 0.995) {
        const PhaseShift ps = phase_correlate(tc, sc);
        const double max_shift = 0.38 * static_cast<double>(std::max(wc, hc));
        if (std::isfinite(ps.dx) && std::isfinite(ps.dy)
                && std::max(std::abs(ps.dx), std::abs(ps.dy)) <= max_shift
                && ps.response > 0.015) {
            for (double sgn : {1.0, -1.0}) {
                double W_try[9];
                set_identity(W_try);
                W_try[2] = sgn * ps.dx;
                W_try[5] = sgn * ps.dy;
                auto [rho_try, valid_try] = openfocus::ecc_eval_rho_warped_cpp(
                    tc, sc, W_try, 1, hc - 1, 1, wc - 1, false);
                if (valid_try > 0 && std::isfinite(rho_try) && rho_try > best_rho_c + 0.005) {
                    best_rho_c = rho_try;
                    std::memcpy(W_init, W_try, sizeof(W_init));
                }
            }
        }
    }

    auto [ok, final_cc, W_f32] = openfocus::ecc_refine_pyramids_cpp(
        tpl_pyr.views, src_pyr.views, W_init, stats.rho_ident,
        kEccMaxIter, kEccEps, n_threads);
    if (!ok || W_f32.size() != 9u || !std::isfinite(final_cc)) {
        return false;
    }

    double W_work[9];
    for (int k = 0; k < 9; ++k) {
        W_work[k] = static_cast<double>(W_f32[static_cast<size_t>(k)]);
    }
    const double sx = static_cast<double>(t0.width) / static_cast<double>(full_w);
    const double sy = static_cast<double>(t0.height) / static_cast<double>(full_h);
    double W_full[9];
    scale_matrix_to_full(W_work, sx, sy, W_full);
    if (!check_motion_bounds(W_full, full_h, full_w)) {
        return false;
    }
    std::memcpy(out_W_full, W_full, sizeof(W_full));
    out_cc = final_cc;
    return true;
}

}  // namespace

const void* lanczos4_weight_table(int itemsize) {
    if (itemsize == 1) {
        return lanczos4_table_q15().data();
    }
    if (itemsize == 2) {
        return lanczos4_table_f32().data();
    }
    throw std::invalid_argument("lanczos4_weight_table: itemsize must be 1 or 2");
}

NativeEccAlignResult solve_tiff_stack_ecc(
    const std::vector<TiffFrameSpec>& specs,
    int itemsize,
    int64_t height,
    int64_t width,
    int n_threads,
    const std::function<bool()>& is_cancelled,
    const std::function<void(int, int)>& on_progress,
    std::vector<std::array<double, 3>>* out_exposure_means,
    bool exposure_match_rgb
) {
    const size_t count = specs.size();
    NativeEccAlignResult result{};
    result.minv.assign(count * 9u, 0.0);
    for (size_t i = 0u; i < count; ++i) {
        set_identity(result.minv.data() + i * 9u);
    }
    if (out_exposure_means != nullptr) {
        out_exposure_means->assign(count, std::array<double, 3>{0.0, 0.0, 0.0});
    }
    if (count < 2u || height < 16 || width < 16) {
        return result;
    }
    if (itemsize != 1 && itemsize != 2) {
        throw std::invalid_argument("solve_tiff_stack_ecc: itemsize must be 1 or 2");
    }

    auto cancelled_now = [&]() -> bool {
        return is_cancelled && is_cancelled();
    };
    if (cancelled_now()) {
        result.cancelled = true;
        return result;
    }

    const int threads = std::max(1, n_threads);
    const size_t frame_bytes = static_cast<size_t>(height) * static_cast<size_t>(width)
        * 3u * static_cast<size_t>(itemsize);
    std::vector<uint8_t> raw_buf(frame_bytes);

    int work_h = static_cast<int>(height);
    int work_w = static_cast<int>(width);
    const int64_t max_dim = std::max(height, width);
    if (max_dim > kMaxEccWorkDim) {
        const double scale = static_cast<double>(kMaxEccWorkDim) / static_cast<double>(max_dim);
        work_h = std::max(16, static_cast<int>(std::llround(static_cast<double>(height) * scale)));
        work_w = std::max(16, static_cast<int>(std::llround(static_cast<double>(width) * scale)));
    }

    auto load_pyramid = [&](size_t frame_idx) -> GrayPyramid {
        openfocus::read_rgb_tiff_into(
            specs[frame_idx], raw_buf.data(), frame_bytes, itemsize, height, width, threads, true);
        if (out_exposure_means != nullptr) {
            (*out_exposure_means)[frame_idx] = openfocus::native_exposure::compute_frame_rgb_means(
                raw_buf.data(), itemsize, height, width, exposure_match_rgb, threads);
        }
        return build_gray_pyramid(
            raw_buf.data(), itemsize, height, width, work_h, work_w, threads);
    };

    const size_t ref_idx = count / 2u;
    result.ref_frame = ref_idx;
    const int total_pairs = static_cast<int>(count - 1u);
    int done_pairs = 0;
    double cc_sum = 0.0;

    const GrayPyramid ref_pyr = load_pyramid(ref_idx);
    if (cancelled_now()) {
        result.cancelled = true;
        return result;
    }

    auto align_chain_step = [&](
        const GrayPyramid& prev_pyr,
        const double* prev_minv,
        size_t curr_idx,
        GrayPyramid& curr_pyr_out
    ) -> bool {
        if (cancelled_now()) {
            result.cancelled = true;
            return false;
        }
        curr_pyr_out = load_pyramid(curr_idx);
        if (cancelled_now()) {
            result.cancelled = true;
            return false;
        }

        double W_step[9];
        double cc = -2.0;
        double* dst_minv = result.minv.data() + curr_idx * 9u;
        if (solve_pair_ecc(prev_pyr, curr_pyr_out, height, width, threads, W_step, cc)) {
            mat3_mul(W_step, prev_minv, dst_minv);
            if (!check_motion_bounds(dst_minv, height, width)) {
                std::memcpy(dst_minv, prev_minv, sizeof(double) * 9u);
                result.fallback_pairs += 1u;
            } else {
                result.converged_pairs += 1u;
                cc_sum += cc;
            }
        } else if (solve_pair_ecc(ref_pyr, curr_pyr_out, height, width, threads, W_step, cc)) {
            std::memcpy(dst_minv, W_step, sizeof(double) * 9u);
            result.converged_pairs += 1u;
            cc_sum += cc;
        } else {
            std::memcpy(dst_minv, prev_minv, sizeof(double) * 9u);
            result.fallback_pairs += 1u;
        }

        done_pairs += 1;
        if (on_progress) {
            on_progress(done_pairs, total_pairs);
        }
        if (cancelled_now()) {
            result.cancelled = true;
            return false;
        }
        return true;
    };

    // Forward sweep: ref_idx + 1 .. count - 1
    {
        const GrayPyramid* prev_ptr = &ref_pyr;
        GrayPyramid prev_owned;
        for (size_t idx = ref_idx + 1u; idx < count; ++idx) {
            GrayPyramid curr_pyr;
            const double* prev_minv = result.minv.data() + (idx - 1u) * 9u;
            if (!align_chain_step(*prev_ptr, prev_minv, idx, curr_pyr)) {
                return result;
            }
            prev_owned = std::move(curr_pyr);
            prev_ptr = &prev_owned;
        }
    }

    // Backward sweep: ref_idx - 1 .. 0
    if (ref_idx > 0u) {
        const GrayPyramid* prev_ptr = &ref_pyr;
        GrayPyramid prev_owned;
        for (size_t step = 0u; step < ref_idx; ++step) {
            const size_t idx = ref_idx - 1u - step;
            GrayPyramid curr_pyr;
            const double* prev_minv = result.minv.data() + (idx + 1u) * 9u;
            if (!align_chain_step(*prev_ptr, prev_minv, idx, curr_pyr)) {
                return result;
            }
            prev_owned = std::move(curr_pyr);
            prev_ptr = &prev_owned;
        }
    }

    if (result.converged_pairs > 0u) {
        result.mean_correlation = cc_sum / static_cast<double>(result.converged_pairs);
    } else {
        result.mean_correlation = 0.0;
    }
    return result;
}

}  // namespace native_align
}  // namespace openfocus
