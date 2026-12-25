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

}  // namespace openfocus
