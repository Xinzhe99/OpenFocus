#include "stereo_3d_kernels.hpp"

#include "thread_pool.hpp"
#include "thread_scratch.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <vector>

namespace openfocus {
namespace {

struct WarpRowScratch {
    std::vector<uint64_t> zbuf;
    std::vector<int32_t> src;
    std::vector<int32_t> right;
};

// numpy rint (round half to even) followed by an int32 cast.
inline int32_t rint_to_i32(float v) noexcept {
    if (!std::isfinite(v)) {
        return std::numeric_limits<int32_t>::min();
    }
    const float r = std::nearbyint(v);
    if (r < -2147483648.0f || r >= 2147483648.0f) {
        return std::numeric_limits<int32_t>::min();
    }
    return static_cast<int32_t>(r);
}

void warp_eye_impl(const uint8_t* bgr, const float* depth01, uint8_t* out,
                   int32_t height, int32_t width, float sign, float disparity_px,
                   float convergence, int32_t num_threads) {
    // Match Python: np.float32(max_disparity_px * shift_sign) computed in double.
    const float scale = static_cast<float>(static_cast<double>(disparity_px) *
                                           static_cast<double>(sign));
    const float conv = convergence;
    const bool left_bias = sign > 0.0f;
    const int64_t row_bytes = static_cast<int64_t>(width) * 3;
    parallel_bands(height, 32, num_threads, [&](int64_t r0, int64_t r1) {
        WarpRowScratch& scratch = thread_scratch<WarpRowScratch>();
        if (static_cast<int32_t>(scratch.zbuf.size()) < width) {
            scratch.zbuf.resize(static_cast<size_t>(width));
            scratch.src.resize(static_cast<size_t>(width));
            scratch.right.resize(static_cast<size_t>(width));
        }
        uint64_t* zbuf = scratch.zbuf.data();
        int32_t* src = scratch.src.data();
        int32_t* right = scratch.right.data();
        for (int64_t y = r0; y < r1; ++y) {
            const float* drow = depth01 + y * width;
            const uint8_t* brow = bgr + y * row_bytes;
            uint8_t* orow = out + y * row_bytes;
            std::fill_n(zbuf, static_cast<size_t>(width), uint64_t{0});
            for (int32_t x = 0; x < width; ++x) {
                const float d = drow[x];
                const int32_t dst = rint_to_i32(static_cast<float>(x) + (d - conv) * scale);
                if (dst < 0 || dst >= width) {
                    continue;
                }
                uint32_t bits;
                std::memcpy(&bits, &d, sizeof(bits));
                const uint64_t packed =
                    ((static_cast<uint64_t>(bits) + 1ull) << 32) |
                    static_cast<uint64_t>(static_cast<uint32_t>(x));
                if (packed > zbuf[dst]) {
                    zbuf[dst] = packed;
                }
            }
            for (int32_t x = 0; x < width; ++x) {
                const uint64_t v = zbuf[x];
                src[x] = v > 0 ? static_cast<int32_t>(v & 0xFFFFFFFFull) : 0;
            }
            int32_t nearest = width;
            for (int32_t x = width - 1; x >= 0; --x) {
                if (zbuf[x] > 0) {
                    nearest = x;
                }
                right[x] = nearest;
            }
            int32_t left_nearest = -1;
            for (int32_t x = 0; x < width; ++x) {
                if (zbuf[x] > 0) {
                    left_nearest = x;
                } else {
                    int32_t chosen = left_bias
                        ? (left_nearest >= 0 ? left_nearest : right[x])
                        : (right[x] < width ? right[x] : left_nearest);
                    if (chosen < 0) {
                        chosen = 0;
                    } else if (chosen >= width) {
                        chosen = width - 1;
                    }
                    src[x] = src[chosen];
                }
                const uint8_t* sp = brow + static_cast<int64_t>(src[x]) * 3;
                uint8_t* dp = orow + static_cast<int64_t>(x) * 3;
                dp[0] = sp[0];
                dp[1] = sp[1];
                dp[2] = sp[2];
            }
        }
    });
}

// OpenCV BORDER_REFLECT_101 index mapping (works for repeated reflection).
inline int32_t reflect101(int32_t idx, int32_t n) noexcept {
    if (n <= 1) {
        return 0;
    }
    const int32_t period = 2 * (n - 1);
    int32_t m = idx % period;
    if (m < 0) {
        m += period;
    }
    return m < n ? m : period - m;
}

void gaussian_kernel(float sigma, std::vector<float>& kernel) {
    // OpenCV ksize for CV_32F with ksize=(0,0): cvRound(sigma*8 + 1) | 1.
    int ksize = static_cast<int>(std::lrint(static_cast<double>(sigma) * 8.0 + 1.0)) | 1;
    if (ksize < 1) {
        ksize = 1;
    }
    const int radius = ksize / 2;
    std::vector<double> weights(static_cast<size_t>(ksize));
    const double denom = 2.0 * static_cast<double>(sigma) * static_cast<double>(sigma);
    double sum = 0.0;
    for (int i = 0; i < ksize; ++i) {
        const double x = static_cast<double>(i - radius);
        weights[static_cast<size_t>(i)] = std::exp(-(x * x) / denom);
        sum += weights[static_cast<size_t>(i)];
    }
    kernel.resize(static_cast<size_t>(ksize));
    for (int i = 0; i < ksize; ++i) {
        kernel[static_cast<size_t>(i)] = static_cast<float>(weights[static_cast<size_t>(i)] / sum);
    }
}

void blur_separable(const float* src, float* dst, std::vector<float>& temp,
                    int32_t height, int32_t width, float sigma, int32_t num_threads) {
    std::vector<float> kernel;
    gaussian_kernel(sigma, kernel);
    const int32_t radius = static_cast<int32_t>(kernel.size()) / 2;
    const float* k = kernel.data();
    // Horizontal pass: rows into temp.
    parallel_bands(height, 32, num_threads, [&](int64_t r0, int64_t r1) {
        for (int64_t y = r0; y < r1; ++y) {
            const float* row = src + y * width;
            float* out_row = temp.data() + y * width;
            for (int32_t x = 0; x < width; ++x) {
                double acc = 0.0;
                for (int32_t j = -radius; j <= radius; ++j) {
                    acc += static_cast<double>(k[j + radius]) *
                           static_cast<double>(row[reflect101(x + j, width)]);
                }
                out_row[x] = static_cast<float>(acc);
            }
        }
    });
    // Vertical pass: columns from temp into dst.
    parallel_bands(height, 32, num_threads, [&](int64_t r0, int64_t r1) {
        for (int64_t y = r0; y < r1; ++y) {
            float* out_row = dst + y * width;
            for (int32_t x = 0; x < width; ++x) {
                double acc = 0.0;
                for (int32_t j = -radius; j <= radius; ++j) {
                    const int32_t yy = reflect101(static_cast<int32_t>(y) + j, height);
                    acc += static_cast<double>(k[j + radius]) *
                           static_cast<double>(temp[static_cast<int64_t>(yy) * width + x]);
                }
                out_row[x] = static_cast<float>(acc);
            }
        }
    });
}

void normals_from_height(float* smooth_buf, const float* z, float* nx, float* ny,
                         float* nz, int32_t height, int32_t width, float relief,
                         int32_t num_threads) {
    const float* s = smooth_buf != nullptr ? smooth_buf : z;
    const float strength = static_cast<float>(2.4 * static_cast<double>(relief) + 0.35);
    parallel_bands(height, 32, num_threads, [&](int64_t r0, int64_t r1) {
        for (int64_t yy = r0; yy < r1; ++yy) {
            const int32_t y = static_cast<int32_t>(yy);
            const float* srow = s + yy * width;
            const float* prev_row = y > 0 ? srow - width : srow;
            const float* next_row = y + 1 < height ? srow + width : srow;
            const int64_t base = yy * width;
            for (int32_t x = 0; x < width; ++x) {
                float dx;
                if (x == 0) {
                    dx = srow[1] - srow[0];
                } else if (x == width - 1) {
                    dx = srow[width - 1] - srow[width - 2];
                } else {
                    dx = (srow[x + 1] - srow[x - 1]) * 0.5f;
                }
                float dy;
                if (y == 0) {
                    dy = next_row[x] - srow[x];
                } else if (y == height - 1) {
                    dy = srow[x] - prev_row[x];
                } else {
                    dy = (next_row[x] - prev_row[x]) * 0.5f;
                }
                const float vx = -dx * strength;
                const float vy = dy * strength;
                const float inv = 1.0f / std::sqrt(vx * vx + vy * vy + 1.0f);
                nx[base + x] = vx * inv;
                ny[base + x] = vy * inv;
                nz[base + x] = inv;
            }
        }
    });
}

inline void store_f32_le(uint8_t* dst, float value) noexcept {
    uint32_t bits;
    std::memcpy(&bits, &value, sizeof(bits));
    dst[0] = static_cast<uint8_t>(bits & 0xFFu);
    dst[1] = static_cast<uint8_t>((bits >> 8) & 0xFFu);
    dst[2] = static_cast<uint8_t>((bits >> 16) & 0xFFu);
    dst[3] = static_cast<uint8_t>((bits >> 24) & 0xFFu);
}

inline void write_stl_facet(uint8_t* dst, float p0x, float p0y, float p0z,
                            float p1x, float p1y, float p1z,
                            float p2x, float p2y, float p2z) noexcept {
    const double e1x = static_cast<double>(p1x) - static_cast<double>(p0x);
    const double e1y = static_cast<double>(p1y) - static_cast<double>(p0y);
    const double e1z = static_cast<double>(p1z) - static_cast<double>(p0z);
    const double e2x = static_cast<double>(p2x) - static_cast<double>(p0x);
    const double e2y = static_cast<double>(p2y) - static_cast<double>(p0y);
    const double e2z = static_cast<double>(p2z) - static_cast<double>(p0z);
    double nx = e1y * e2z - e1z * e2y;
    double ny = e1z * e2x - e1x * e2z;
    double nz = e1x * e2y - e1y * e2x;
    const double len = std::sqrt(nx * nx + ny * ny + nz * nz);
    if (len > 0.0) {
        nx /= len;
        ny /= len;
        nz /= len;
    }
    uint8_t* p = dst;
    store_f32_le(p, static_cast<float>(nx));
    p += 4;
    store_f32_le(p, static_cast<float>(ny));
    p += 4;
    store_f32_le(p, static_cast<float>(nz));
    p += 4;
    store_f32_le(p, p0x);
    p += 4;
    store_f32_le(p, p0y);
    p += 4;
    store_f32_le(p, p0z);
    p += 4;
    store_f32_le(p, p1x);
    p += 4;
    store_f32_le(p, p1y);
    p += 4;
    store_f32_le(p, p1z);
    p += 4;
    store_f32_le(p, p2x);
    p += 4;
    store_f32_le(p, p2y);
    p += 4;
    store_f32_le(p, p2z);
    p += 4;
    p[0] = 0;
    p[1] = 0;
}

}  // namespace

int32_t of_stereo_warp_eye(const uint8_t* bgr, const float* depth01, uint8_t* out,
                           int32_t height, int32_t width, float sign, float disparity_px,
                           float convergence, int32_t num_threads) {
    if (height <= 0 || width <= 0) {
        return 0;
    }
    if (bgr == nullptr || depth01 == nullptr || out == nullptr) {
        return -1;
    }
    warp_eye_impl(bgr, depth01, out, height, width, sign, disparity_px, convergence,
                  num_threads > 0 ? num_threads : 1);
    return 0;
}

int32_t of_heightfield_normals(const float* z, float* nx, float* ny, float* nz,
                               int32_t height, int32_t width, float relief,
                               float blur_sigma, int32_t num_threads) {
    if (height <= 0 || width <= 0) {
        return 0;
    }
    if (z == nullptr || nx == nullptr || ny == nullptr || nz == nullptr) {
        return -1;
    }
    if (height < 2 || width < 2) {
        return -1;  // numpy.gradient needs at least two samples per axis
    }
    const int threads = num_threads > 0 ? num_threads : 1;
    const size_t total = static_cast<size_t>(height) * static_cast<size_t>(width);
    if (blur_sigma > 0.0f) {
        std::vector<float> temp(total);
        std::vector<float> smooth(total);
        blur_separable(z, smooth.data(), temp, height, width, blur_sigma, threads);
        normals_from_height(smooth.data(), z, nx, ny, nz, height, width, relief, threads);
    } else {
        normals_from_height(nullptr, z, nx, ny, nz, height, width, relief, threads);
    }
    return 0;
}

int32_t of_heightfield_scatter_zbuf(const int32_t* px, const int32_t* py,
                                    const float* depth, const uint8_t* valid,
                                    int64_t n, int32_t x0, int32_t y0, int32_t rw,
                                    int32_t rh, float dmin, float dmax,
                                    uint64_t* zbuf_roi) {
    if (n < 0 || rw < 0 || rh < 0) {
        return -1;
    }
    if (rw == 0 || rh == 0) {
        return 0;
    }
    if (zbuf_roi == nullptr) {
        return -1;
    }
    if (n > 0 && (px == nullptr || py == nullptr || depth == nullptr || valid == nullptr)) {
        return -1;
    }
    const size_t total = static_cast<size_t>(rw) * static_cast<size_t>(rh);
    std::fill_n(zbuf_roi, total, uint64_t{0});
    const bool has_depth_range = dmax > dmin;
    const float scale = has_depth_range
        ? static_cast<float>(65534.0 / (static_cast<double>(dmax) - static_cast<double>(dmin)))
        : 0.0f;
    for (int64_t idx = 0; idx < n; ++idx) {
        if (valid[idx] == 0) {
            continue;
        }
        const int64_t cx = static_cast<int64_t>(px[idx]) - static_cast<int64_t>(x0);
        const int64_t cy = static_cast<int64_t>(py[idx]) - static_cast<int64_t>(y0);
        if (cx < 0 || cx >= rw || cy < 0 || cy >= rh) {
            continue;
        }
        uint64_t q = 1ULL;
        if (has_depth_range) {
            const float scaled = (depth[idx] - dmin) * scale;
            const float r = std::nearbyint(scaled);
            q = static_cast<uint64_t>(r < 0.0f ? 0.0f : r) + 1ULL;
        }
        const uint64_t key = (q << 32) | static_cast<uint64_t>(idx);
        const size_t pos = static_cast<size_t>(cy) * static_cast<size_t>(rw) +
                           static_cast<size_t>(cx);
        if (key > zbuf_roi[pos]) {
            zbuf_roi[pos] = key;
        }
    }
    return 0;
}

int32_t of_heightfield_shade_colors(const uint8_t* albedo_rgb, const float* nx,
                                    const float* ny, const float* nz, int64_t n,
                                    float lkx, float lky, float lkz,
                                    float lfx, float lfy, float lfz,
                                    float ambient, float key_intensity,
                                    float fill_intensity, float spec_gain,
                                    float hx, float hy, float hz, float shininess,
                                    uint8_t* out_rgb, int32_t num_threads) {
    if (n < 0) {
        return -1;
    }
    if (n == 0) {
        return 0;
    }
    if (albedo_rgb == nullptr || nx == nullptr || ny == nullptr || nz == nullptr ||
        out_rgb == nullptr) {
        return -1;
    }
    auto clampf = [](float v, float lo, float hi) noexcept {
        return v < lo ? lo : (v > hi ? hi : v);
    };
    const bool has_spec = spec_gain > 1e-4f;
    parallel_bands(n, 1024, num_threads, [&](int64_t v0, int64_t v1) {
        for (int64_t i = v0; i < v1; ++i) {
            const float x = nx[i];
            const float y = ny[i];
            const float z = nz[i];
            const float ndotl_k = clampf(x * lkx + y * lky + z * lkz, 0.0f, 1.0f);
            const float ndotl_f = clampf(x * lfx + y * lfy + z * lfz, 0.0f, 1.0f);
            const float diff = ambient + key_intensity * ndotl_k +
                               fill_intensity * ndotl_f;
            float spec = 0.0f;
            if (has_spec) {
                const float ndoth = clampf(x * hx + y * hy + z * hz, 0.0f, 1.0f);
                spec = std::pow(ndoth, shininess) * spec_gain;
            }
            const uint8_t* src = albedo_rgb + i * 3;
            uint8_t* dst = out_rgb + i * 3;
            for (int c = 0; c < 3; ++c) {
                const float val = clampf(static_cast<float>(src[c]) * diff + spec,
                                         0.0f, 255.0f);
                dst[c] = static_cast<uint8_t>(val);
            }
        }
    });
    return 0;
}

int32_t of_heightfield_resolve_canvas(const uint64_t* zbuf_roi,
                                      const uint8_t* shaded_rgb, int64_t n_verts,
                                      uint8_t* canvas_rgb, int32_t canvas_w,
                                      int32_t x0, int32_t y0, int32_t rw,
                                      int32_t rh, int32_t num_threads) {
    if (n_verts < 0 || rw < 0 || rh < 0 || canvas_w <= 0) {
        return -1;
    }
    if (rw == 0 || rh == 0) {
        return 0;
    }
    if (zbuf_roi == nullptr || shaded_rgb == nullptr || canvas_rgb == nullptr) {
        return -1;
    }
    parallel_bands(rh, 32, num_threads, [&](int64_t r0, int64_t r1) {
        for (int64_t ry = r0; ry < r1; ++ry) {
            const uint64_t* zrow = zbuf_roi + ry * rw;
            uint8_t* crow = canvas_rgb +
                ((static_cast<int64_t>(y0) + ry) * canvas_w + x0) * 3;
            for (int32_t rx = 0; rx < rw; ++rx) {
                const uint64_t entry = zrow[rx];
                if (entry != 0) {
                    const int64_t idx = static_cast<int64_t>(entry & 0xFFFFFFFFULL);
                    const uint8_t* sp = shaded_rgb + idx * 3;
                    uint8_t* dp = crow + static_cast<int64_t>(rx) * 3;
                    dp[0] = sp[0];
                    dp[1] = sp[1];
                    dp[2] = sp[2];
                }
            }
        }
    });
    return 0;
}

int32_t of_zbuf_fill_holes(uint64_t* zbuf_roi, const uint8_t* inside_surface,
                           int32_t rh, int32_t rw, int32_t max_passes) {
    if (rh < 0 || rw < 0) {
        return -1;
    }
    if (rh == 0 || rw == 0) {
        return 0;
    }
    if (zbuf_roi == nullptr || inside_surface == nullptr) {
        return -1;
    }
    if (rh < 2 || rw < 2 || max_passes <= 0) {
        return 0;
    }
    const size_t total = static_cast<size_t>(rh) * static_cast<size_t>(rw);
    size_t holes_remaining = 0;
    for (size_t i = 0; i < total; ++i) {
        if (zbuf_roi[i] == 0 && inside_surface[i] != 0) {
            ++holes_remaining;
        }
    }
    if (holes_remaining == 0) {
        return 0;
    }
    std::vector<uint64_t> nb_h(total);
    std::vector<uint64_t> nb_v(total);
    for (int32_t pass = 0; pass < max_passes; ++pass) {
        // Horizontal 1x3 max into nb_h (separated exactly like the NumPy ops).
        for (int32_t y = 0; y < rh; ++y) {
            const uint64_t* zrow = zbuf_roi + static_cast<size_t>(y) * static_cast<size_t>(rw);
            uint64_t* hrow = nb_h.data() + static_cast<size_t>(y) * static_cast<size_t>(rw);
            for (int32_t x = 0; x < rw; ++x) {
                hrow[x] = zrow[x];
            }
            for (int32_t x = 1; x < rw; ++x) {
                if (zrow[x - 1] > hrow[x]) {
                    hrow[x] = zrow[x - 1];
                }
            }
            for (int32_t x = 0; x < rw - 1; ++x) {
                if (zrow[x + 1] > hrow[x]) {
                    hrow[x] = zrow[x + 1];
                }
            }
        }
        // Vertical 3x1 max into nb_v.
        std::copy(nb_h.begin(), nb_h.end(), nb_v.begin());
        for (int32_t y = 1; y < rh; ++y) {
            const uint64_t* hprev = nb_h.data() + static_cast<size_t>(y - 1) * static_cast<size_t>(rw);
            uint64_t* vrow = nb_v.data() + static_cast<size_t>(y) * static_cast<size_t>(rw);
            for (int32_t x = 0; x < rw; ++x) {
                if (hprev[x] > vrow[x]) {
                    vrow[x] = hprev[x];
                }
            }
        }
        for (int32_t y = 0; y < rh - 1; ++y) {
            const uint64_t* hnext = nb_h.data() + static_cast<size_t>(y + 1) * static_cast<size_t>(rw);
            uint64_t* vrow = nb_v.data() + static_cast<size_t>(y) * static_cast<size_t>(rw);
            for (int32_t x = 0; x < rw; ++x) {
                if (hnext[x] > vrow[x]) {
                    vrow[x] = hnext[x];
                }
            }
        }
        size_t filled = 0;
        for (int32_t y = 0; y < rh; ++y) {
            uint64_t* zrow = zbuf_roi + static_cast<size_t>(y) * static_cast<size_t>(rw);
            const uint8_t* irow = inside_surface + static_cast<size_t>(y) * static_cast<size_t>(rw);
            const uint64_t* vrow = nb_v.data() + static_cast<size_t>(y) * static_cast<size_t>(rw);
            for (int32_t x = 0; x < rw; ++x) {
                if (zrow[x] == 0 && irow[x] != 0 && vrow[x] != 0) {
                    zrow[x] = vrow[x];
                    ++filled;
                    --holes_remaining;
                }
            }
        }
        if (filled == 0 || holes_remaining == 0) {
            break;
        }
    }
    return 0;
}

int32_t of_html3d_pack_heightfield_bgra(const float* z01, const uint8_t* valid,
                                        uint8_t* out_bgra, int32_t height,
                                        int32_t width, bool invert_depth,
                                        int32_t num_threads) {
    if (height <= 0 || width <= 0 || z01 == nullptr || valid == nullptr ||
        out_bgra == nullptr) {
        return -1;
    }
    parallel_bands(height, 32, num_threads, [&](int64_t r0, int64_t r1) {
        for (int64_t y = r0; y < r1; ++y) {
            const float* zrow = z01 + y * width;
            const uint8_t* vrow = valid + y * width;
            uint8_t* orow = out_bgra + y * static_cast<int64_t>(width) * 4;
            for (int32_t x = 0; x < width; ++x) {
                uint8_t* dst = orow + static_cast<size_t>(x) * 4;
                if (vrow[x] != 0) {
                    float zc = zrow[x];
                    if (zc < 0.0f) {
                        zc = 0.0f;
                    } else if (zc > 1.0f) {
                        zc = 1.0f;
                    }
                    const float v = invert_depth ? (1.0f - zc) : zc;
                    const uint16_t q = static_cast<uint16_t>(std::nearbyintf(v * 65534.0f) + 1.0f);
                    dst[0] = 255;
                    dst[1] = static_cast<uint8_t>(q & 0xFFu);
                    dst[2] = static_cast<uint8_t>(q >> 8);
                    dst[3] = 255;
                } else {
                    dst[0] = 0;
                    dst[1] = 0;
                    dst[2] = 0;
                    dst[3] = 255;
                }
            }
        }
    });
    return 0;
}

int32_t of_html3d_despike_mad_f32(const float* filled, const float* med5,
                                  const uint8_t* valid, float* out,
                                  int32_t height, int32_t width,
                                  int32_t num_threads) {
    if (height <= 0 || width <= 0 || filled == nullptr || med5 == nullptr ||
        valid == nullptr || out == nullptr) {
        return -1;
    }
    const size_t n = static_cast<size_t>(height) * static_cast<size_t>(width);
    std::vector<float> buf;
    buf.reserve(n);
    for (size_t p = 0; p < n; ++p) {
        if (valid[p] != 0) {
            buf.push_back(std::fabs(filled[p] - med5[p]));
        }
    }
    if (buf.empty()) {
        std::copy(filled, filled + n, out);
        return 0;
    }
    const size_t m = buf.size();
    const size_t mid = m / 2;
    std::nth_element(buf.begin(), buf.begin() + static_cast<ptrdiff_t>(mid), buf.end());
    float mad = buf[mid];
    if ((m & 1u) == 0u) {
        const float lower = *std::max_element(buf.begin(), buf.begin() + static_cast<ptrdiff_t>(mid));
        mad = (lower + mad) * 0.5f;
    }
    const float thresh = std::max(0.06f, static_cast<float>(3.5 * 1.4826 * static_cast<double>(mad)));

    buf.clear();
    for (size_t p = 0; p < n; ++p) {
        const float f = filled[p];
        const float md = med5[p];
        const float v = (std::fabs(f - md) > thresh) ? md : f;
        out[p] = v;
        if (valid[p] != 0) {
            buf.push_back(v);
        }
    }

    auto nth_percentile = [&](double q) -> double {
        if (m == 1) {
            return static_cast<double>(buf[0]);
        }
        const double pos = (q / 100.0) * static_cast<double>(m - 1);
        const size_t lo = static_cast<size_t>(std::floor(pos));
        const size_t hi = (lo + 1 < m) ? (lo + 1) : (m - 1);
        const double frac = pos - static_cast<double>(lo);
        std::nth_element(buf.begin(), buf.begin() + static_cast<ptrdiff_t>(lo), buf.end());
        const double a = static_cast<double>(buf[lo]);
        if (hi == lo) {
            return a;
        }
        const double b = static_cast<double>(*std::min_element(
            buf.begin() + static_cast<ptrdiff_t>(lo + 1), buf.end()));
        return a + (b - a) * frac;
    };
    const double p1 = nth_percentile(1.0);
    const double p99 = nth_percentile(99.0);
    if (p99 > p1 + 1e-5) {
        const float lo_bound = static_cast<float>(p1);
        const float hi_bound = static_cast<float>(p99);
        parallel_bands(height, 64, num_threads, [&](int64_t r0, int64_t r1) {
            for (int64_t i = r0; i < r1; ++i) {
                float* row = out + static_cast<size_t>(i) * static_cast<size_t>(width);
                for (int32_t x = 0; x < width; ++x) {
                    float v = row[x];
                    if (v < lo_bound) {
                        row[x] = lo_bound;
                    } else if (v > hi_bound) {
                        row[x] = hi_bound;
                    }
                }
            }
        });
    }
    return 0;
}

void of_mesh_build_stl_facets_cpp(const double* xs, int32_t gw, const double* ys,
                                  int32_t gh, const float* height,
                                  const uint8_t* cells, int32_t row_start,
                                  int32_t row_end, const int32_t* row_offsets,
                                  double z_scale, uint8_t* out_bytes,
                                  int32_t num_threads) {
    if (xs == nullptr || ys == nullptr || height == nullptr || cells == nullptr ||
        row_offsets == nullptr || out_bytes == nullptr || gw < 2 || gh < 2 ||
        row_start < 0 || row_end <= row_start || row_end > gh - 1) {
        return;
    }
    const int32_t cw = gw - 1;
    const float z_mult = static_cast<float>(z_scale);
    const bool unit_z = z_scale == 1.0;
    parallel_bands(row_end - row_start, 32, num_threads, [&](int64_t rr0, int64_t rr1) {
        for (int64_t rr = rr0; rr < rr1; ++rr) {
            const int32_t r = row_start + static_cast<int32_t>(rr);
            const uint8_t* crow = cells + static_cast<size_t>(r) * static_cast<size_t>(cw);
            int32_t cell_index = row_offsets[rr];
            const float y0 = static_cast<float>(ys[r]);
            const float y1 = static_cast<float>(ys[r + 1]);
            const int64_t hrow0 = static_cast<int64_t>(r) * gw;
            const int64_t hrow1 = hrow0 + gw;
            for (int32_t c = 0; c < cw; ++c) {
                if (crow[c] == 0) {
                    continue;
                }
                const float x0 = static_cast<float>(xs[c]);
                const float x1 = static_cast<float>(xs[c + 1]);
                const float z00 = unit_z ? height[hrow0 + c]
                    : static_cast<float>(height[hrow0 + c] * z_mult);
                const float z01 = unit_z ? height[hrow0 + c + 1]
                    : static_cast<float>(height[hrow0 + c + 1] * z_mult);
                const float z10 = unit_z ? height[hrow1 + c]
                    : static_cast<float>(height[hrow1 + c] * z_mult);
                const float z11 = unit_z ? height[hrow1 + c + 1]
                    : static_cast<float>(height[hrow1 + c + 1] * z_mult);
                uint8_t* dst = out_bytes + static_cast<size_t>(cell_index) * 100u;
                ++cell_index;
                write_stl_facet(dst, x0, y0, z00, x0, y1, z10, x1, y0, z01);
                write_stl_facet(dst + 50, x1, y0, z01, x0, y1, z10, x1, y1, z11);
            }
        }
    });
}

}  // namespace openfocus
