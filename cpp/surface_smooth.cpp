#include "surface_smooth.hpp"

#include "thread_pool.hpp"
#include "thread_scratch.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <vector>

namespace openfocus {
namespace {

inline int clamp_index(int v, int n) noexcept {
    return v < 0 ? 0 : (v >= n ? n - 1 : v);
}

struct GaussianKernel {
    int ksize = 0;
    std::vector<float> weights;
};

GaussianKernel make_gaussian_kernel(float sigma) {
    GaussianKernel kernel;
    // OpenCV createGaussianKernels: CV_32F ksize = cvRound(sigma*8 + 1) | 1.
    long long ksize_ll = std::lrint(static_cast<double>(sigma) * 8.0 + 1.0);
    if (ksize_ll < 1) {
        ksize_ll = 1;
    }
    if (ksize_ll > 1000001LL) {
        return kernel;
    }
    kernel.ksize = static_cast<int>(ksize_ll) | 1;
    kernel.weights.resize(static_cast<size_t>(kernel.ksize));
    std::vector<double> raw(static_cast<size_t>(kernel.ksize));
    const double sd = static_cast<double>(sigma);
    const double scale2 = -0.5 / (sd * sd);
    double sum = 0.0;
    for (int i = 0; i < kernel.ksize; ++i) {
        const double x = static_cast<double>(i) - 0.5 * (kernel.ksize - 1);
        const double t = std::exp(x * x * scale2);
        raw[static_cast<size_t>(i)] = t;
        sum += t;
    }
    const double inv = 1.0 / sum;
    for (int i = 0; i < kernel.ksize; ++i) {
        kernel.weights[static_cast<size_t>(i)] =
            static_cast<float>(raw[static_cast<size_t>(i)] * inv);
    }
    return kernel;
}

constexpr float kMadToSigmaScale = static_cast<float>(2.5 * 1.4826);

inline void cswap_f32(float& a, float& b) noexcept {
    const float lo = a < b ? a : b;
    const float hi = a < b ? b : a;
    a = lo;
    b = hi;
}

// Optimal 99-comparator branchless 25-element median selection network (Paeth).
inline float median25_branchless(float p[25]) noexcept {
    cswap_f32(p[0], p[1]);   cswap_f32(p[3], p[4]);   cswap_f32(p[2], p[4]);
    cswap_f32(p[2], p[3]);   cswap_f32(p[6], p[7]);   cswap_f32(p[5], p[7]);
    cswap_f32(p[5], p[6]);   cswap_f32(p[9], p[10]);  cswap_f32(p[8], p[10]);
    cswap_f32(p[8], p[9]);   cswap_f32(p[12], p[13]); cswap_f32(p[11], p[13]);
    cswap_f32(p[11], p[12]); cswap_f32(p[15], p[16]); cswap_f32(p[14], p[16]);
    cswap_f32(p[14], p[15]); cswap_f32(p[18], p[19]); cswap_f32(p[17], p[19]);
    cswap_f32(p[17], p[18]); cswap_f32(p[21], p[22]); cswap_f32(p[20], p[22]);
    cswap_f32(p[20], p[21]); cswap_f32(p[23], p[24]); cswap_f32(p[2], p[5]);
    cswap_f32(p[3], p[6]);   cswap_f32(p[0], p[6]);   cswap_f32(p[0], p[3]);
    cswap_f32(p[4], p[7]);   cswap_f32(p[1], p[7]);   cswap_f32(p[1], p[4]);
    cswap_f32(p[11], p[14]); cswap_f32(p[8], p[14]);  cswap_f32(p[8], p[11]);
    cswap_f32(p[12], p[15]); cswap_f32(p[9], p[15]);  cswap_f32(p[9], p[12]);
    cswap_f32(p[13], p[16]); cswap_f32(p[10], p[16]); cswap_f32(p[10], p[13]);
    cswap_f32(p[20], p[23]); cswap_f32(p[17], p[23]); cswap_f32(p[17], p[20]);
    cswap_f32(p[21], p[24]); cswap_f32(p[18], p[24]); cswap_f32(p[18], p[21]);
    cswap_f32(p[19], p[22]); cswap_f32(p[8], p[17]);  cswap_f32(p[9], p[18]);
    cswap_f32(p[0], p[18]);  cswap_f32(p[0], p[9]);   cswap_f32(p[10], p[19]);
    cswap_f32(p[1], p[19]);  cswap_f32(p[1], p[10]);  cswap_f32(p[11], p[20]);
    cswap_f32(p[2], p[20]);  cswap_f32(p[2], p[11]);  cswap_f32(p[12], p[21]);
    cswap_f32(p[3], p[21]);  cswap_f32(p[3], p[12]);  cswap_f32(p[13], p[22]);
    cswap_f32(p[4], p[22]);  cswap_f32(p[4], p[13]);  cswap_f32(p[14], p[23]);
    cswap_f32(p[5], p[23]);  cswap_f32(p[5], p[14]);  cswap_f32(p[15], p[24]);
    cswap_f32(p[6], p[24]);  cswap_f32(p[6], p[15]);  cswap_f32(p[7], p[16]);
    cswap_f32(p[7], p[19]);  cswap_f32(p[13], p[21]); cswap_f32(p[15], p[23]);
    cswap_f32(p[7], p[13]);  cswap_f32(p[7], p[15]);  cswap_f32(p[1], p[9]);
    cswap_f32(p[3], p[11]);  cswap_f32(p[5], p[17]);  cswap_f32(p[11], p[17]);
    cswap_f32(p[9], p[17]);  cswap_f32(p[4], p[10]);  cswap_f32(p[6], p[12]);
    cswap_f32(p[7], p[14]);  cswap_f32(p[4], p[6]);   cswap_f32(p[4], p[7]);
    cswap_f32(p[12], p[14]); cswap_f32(p[10], p[14]); cswap_f32(p[6], p[7]);
    cswap_f32(p[10], p[12]); cswap_f32(p[6], p[10]);  cswap_f32(p[6], p[17]);
    cswap_f32(p[12], p[17]); cswap_f32(p[7], p[17]);  cswap_f32(p[7], p[10]);
    cswap_f32(p[12], p[18]); cswap_f32(p[7], p[12]);  cswap_f32(p[10], p[18]);
    cswap_f32(p[12], p[20]); cswap_f32(p[10], p[20]); cswap_f32(p[10], p[12]);
    return p[12];
}

inline float median5x5_at(const float* const rows[5], int width, int x,
                          std::array<float, 25>& values) noexcept {
    const int xl2 = x > 1 ? x - 2 : 0;
    const int xl1 = x > 0 ? x - 1 : 0;
    const int xr1 = x + 1 < width ? x + 1 : width - 1;
    const int xr2 = x + 2 < width ? x + 2 : width - 1;
    int n = 0;
    for (int r = 0; r < 5; ++r) {
        const float* row = rows[r];
        values[n++] = row[xl2];
        values[n++] = row[xl1];
        values[n++] = row[x];
        values[n++] = row[xr1];
        values[n++] = row[xr2];
    }
    return median25_branchless(values.data());
}

}  // namespace

int32_t of_surface_separable_gaussian_f32(const float* in, float* out, int32_t height,
                                          int32_t width, float sigma, int32_t num_threads) {
    if (height <= 0 || width <= 0 || in == nullptr || out == nullptr) {
        return -1;
    }
    const size_t total = static_cast<size_t>(height) * static_cast<size_t>(width);
    if (!(sigma > 0.0f)) {
        std::memcpy(out, in, total * sizeof(float));
        return 0;
    }

    const GaussianKernel kernel = make_gaussian_kernel(sigma);
    if (kernel.ksize == 0) {
        return -1;
    }
    const int ksize = kernel.ksize;
    const int radius = ksize / 2;
    const auto& weights = kernel.weights;

    std::vector<float> tmp(total);

    // Horizontal pass (BORDER_REPLICATE) -> tmp.
    parallel_bands(height, 16, num_threads, [&](int64_t y0, int64_t y1) {
        for (int64_t yy = y0; yy < y1; ++yy) {
            const float* srow = in + static_cast<size_t>(yy) * width;
            float* drow = tmp.data() + static_cast<size_t>(yy) * width;
            const int pad_end = width - radius;
            int x = 0;
            // Left border (when radius > 0 and width has an interior).
            const int left_stop = std::min(width, radius);
            for (; x < left_stop; ++x) {
                double sum = 0.0;
                for (int k = 0; k < ksize; ++k) {
                    const int xx = clamp_index(x + k - radius, width);
                    sum += static_cast<double>(weights[static_cast<size_t>(k)]) * srow[xx];
                }
                drow[x] = static_cast<float>(sum);
            }
            // Interior: no clamping.
            const int interior_stop = std::max(x, pad_end);
            for (; x < interior_stop; ++x) {
                double sum = 0.0;
                const float* base = srow + x - radius;
                for (int k = 0; k < ksize; ++k) {
                    sum += static_cast<double>(weights[static_cast<size_t>(k)]) * base[k];
                }
                drow[x] = static_cast<float>(sum);
            }
            // Right border (including when radius >= width).
            for (; x < width; ++x) {
                double sum = 0.0;
                for (int k = 0; k < ksize; ++k) {
                    const int xx = clamp_index(x + k - radius, width);
                    sum += static_cast<double>(weights[static_cast<size_t>(k)]) * srow[xx];
                }
                drow[x] = static_cast<float>(sum);
            }
        }
    });

    struct GaussScratch {
        std::vector<double> acc;
    };

    // Vertical pass (BORDER_REPLICATE): tmp -> out. Accumulate a full row at a
    // time so every kernel tap reads contiguous tmp rows.
    parallel_bands(height, 16, num_threads, [&](int64_t y0, int64_t y1) {
        GaussScratch& scratch = thread_scratch<GaussScratch>();
        if (scratch.acc.size() < static_cast<size_t>(width)) {
            scratch.acc.resize(static_cast<size_t>(width));
        }
        double* acc = scratch.acc.data();
        for (int64_t yy = y0; yy < y1; ++yy) {
            std::fill(acc, acc + width, 0.0);
            const int y = static_cast<int>(yy);
            for (int k = 0; k < ksize; ++k) {
                const int sy = clamp_index(y + k - radius, height);
                const double w = static_cast<double>(weights[static_cast<size_t>(k)]);
                const float* trow = tmp.data() + static_cast<size_t>(sy) * width;
                for (int x = 0; x < width; ++x) {
                    acc[x] += w * static_cast<double>(trow[x]);
                }
            }
            float* orow = out + static_cast<size_t>(y) * width;
            for (int x = 0; x < width; ++x) {
                orow[x] = static_cast<float>(acc[x]);
            }
        }
    });
    return 0;
}

int32_t of_surface_sparse_fill_invalid_sigma2(
        const float* arr, const bool* valid, float* out, int32_t height, int32_t width,
        int32_t max_invalid, int32_t num_threads) {
    if (height <= 0 || width <= 0 || max_invalid < 0) {
        return -1;
    }
    if (arr == nullptr || valid == nullptr || out == nullptr) {
        return -1;
    }
    if (max_invalid == 0) {
        return 1;
    }
    std::vector<int32_t> ys;
    std::vector<int32_t> xs;
    ys.reserve(static_cast<size_t>(std::min<int64_t>(
        static_cast<int64_t>(height) * width, max_invalid)));
    xs.reserve(ys.capacity());
    for (int32_t y = 0; y < height; ++y) {
        const size_t base = static_cast<size_t>(y) * static_cast<size_t>(width);
        for (int32_t x = 0; x < width; ++x) {
            if (!valid[base + static_cast<size_t>(x)]) {
                if (ys.size() >= static_cast<size_t>(max_invalid)) {
                    return 1;
                }
                ys.push_back(y);
                xs.push_back(x);
            }
        }
    }
    parallel_bands(height, 64, num_threads, [&](int64_t y0, int64_t y1) {
        for (int64_t y = y0; y < y1; ++y) {
            const size_t base = static_cast<size_t>(y) * static_cast<size_t>(width);
            for (int32_t x = 0; x < width; ++x) {
                const size_t p = base + static_cast<size_t>(x);
                out[p] = valid[p] ? arr[p] : 0.0f;
            }
        }
    });
    const int32_t count = static_cast<int32_t>(ys.size());
    if (count == 0) {
        return 0;
    }
    const GaussianKernel kernel = make_gaussian_kernel(2.0f);
    if (kernel.ksize != 17) {
        return -1;
    }
    constexpr int kRadius = 8;
    constexpr float kMinDen = 1e-5f;
    const auto& weights = kernel.weights;
    auto blur_at = [&](int y, int x, bool use_values) -> float {
        double tmp[17];
        for (int r = 0; r < 17; ++r) {
            const int yy = clamp_index(y + r - kRadius, height);
            const size_t base = static_cast<size_t>(yy) * static_cast<size_t>(width);
            double sum = 0.0;
            for (int k = 0; k < 17; ++k) {
                const int xx = clamp_index(x + k - kRadius, width);
                const size_t p = base + static_cast<size_t>(xx);
                if (valid[p]) {
                    const float value = use_values ? arr[p] : 1.0f;
                    sum += static_cast<double>(weights[static_cast<size_t>(k)]) *
                           static_cast<double>(value);
                }
            }
            tmp[r] = static_cast<double>(static_cast<float>(sum));
        }
        double sum = 0.0;
        for (int k = 0; k < 17; ++k) {
            sum += static_cast<double>(weights[static_cast<size_t>(k)]) * tmp[k];
        }
        return static_cast<float>(sum);
    };
    std::vector<float> values(static_cast<size_t>(count));
    std::vector<uint8_t> ready(static_cast<size_t>(count), 1);
    parallel_bands(count, 64, num_threads, [&](int64_t p0, int64_t p1) {
        for (int64_t p = p0; p < p1; ++p) {
            const int y = ys[static_cast<size_t>(p)];
            const int x = xs[static_cast<size_t>(p)];
            const float num_blur = blur_at(y, x, true);
            const float den_blur = blur_at(y, x, false);
            if (den_blur > kMinDen) {
                values[static_cast<size_t>(p)] = num_blur / den_blur;
            } else {
                ready[static_cast<size_t>(p)] = 0;
            }
        }
    });
    for (int32_t p = 0; p < count; ++p) {
        if (ready[static_cast<size_t>(p)] == 0) {
            return 1;
        }
    }
    parallel_bands(count, 64, num_threads, [&](int64_t p0, int64_t p1) {
        for (int64_t p = p0; p < p1; ++p) {
            const size_t idx = static_cast<size_t>(ys[static_cast<size_t>(p)]) *
                               static_cast<size_t>(width) +
                               static_cast<size_t>(xs[static_cast<size_t>(p)]);
            out[idx] = values[static_cast<size_t>(p)];
        }
    });
    return 0;
}

int32_t of_surface_confidence_blend(const float* z_despiked, const float* z_filled,
                                    const float* conf, float* out, int32_t height,
                                    int32_t width, float low_thresh, int32_t num_threads) {
    if (height <= 0 || width <= 0 || z_despiked == nullptr || z_filled == nullptr ||
        conf == nullptr || out == nullptr) {
        return -1;
    }
    const float inv_thresh = low_thresh > 0.0f ? low_thresh : 0.0f;
    parallel_bands(height, 32, num_threads, [&](int64_t y0, int64_t y1) {
        for (int64_t yy = y0; yy < y1; ++yy) {
            const size_t base = static_cast<size_t>(yy) * width;
            for (int x = 0; x < width; ++x) {
                const size_t i = base + static_cast<size_t>(x);
                const float a = z_despiked[i];
                const float b = z_filled[i];
                float alpha;
                if (inv_thresh > 0.0f) {
                    alpha = conf[i] / inv_thresh;
                } else {
                    alpha = conf[i] > 0.0f ? 1.0f : 0.0f;
                }
                if (alpha < 0.0f) {
                    alpha = 0.0f;
                } else if (alpha > 1.0f) {
                    alpha = 1.0f;
                }
                out[i] = std::isfinite(b) ? (alpha * a + (1.0f - alpha) * b) : a;
            }
        }
    });
    return 0;
}

int32_t of_surface_despike_5x5_f32(const float* src, float* dst, int32_t height,
                                   int32_t width, float floor_scale, float ceil_scale,
                                   int32_t num_threads) {
    if (height <= 0 || width <= 0 || src == nullptr || dst == nullptr) {
        return -1;
    }
    const size_t total = static_cast<size_t>(height) * static_cast<size_t>(width);
    std::vector<float> alias_buffer;
    float* target = dst;
    if (src == dst) {
        alias_buffer.resize(total);
        target = alias_buffer.data();
    }

    struct DespikeScratch {
        std::vector<float> med;
        std::vector<float> residual;
    };

    parallel_bands(height, 64, num_threads, [&](int64_t y0, int64_t y1) {
        DespikeScratch& scratch = thread_scratch<DespikeScratch>();
        const int band_top = std::max(0, static_cast<int>(y0) - 2);
        const int band_bottom = std::min(height, static_cast<int>(y1) + 2);
        const size_t band_width = static_cast<size_t>(width);
        const size_t scratch_count =
            static_cast<size_t>(band_bottom - band_top) * band_width;
        if (scratch.med.size() < scratch_count) {
            scratch.med.resize(scratch_count);
            scratch.residual.resize(scratch_count);
        }
        std::array<float, 25> window{};

        // Pass A: 5x5 median and absolute residual for the band plus its 2-row halo.
        for (int y = band_top; y < band_bottom; ++y) {
            const float* rows[5];
            for (int r = 0; r < 5; ++r) {
                const int sy = clamp_index(y + r - 2, height);
                rows[r] = src + static_cast<size_t>(sy) * band_width;
            }
            const size_t local = static_cast<size_t>(y - band_top) * band_width;
            const float* srow = src + static_cast<size_t>(y) * band_width;
            float* med_row = scratch.med.data() + local;
            float* residual_row = scratch.residual.data() + local;
            for (int x = 0; x < width; ++x) {
                const float med = median5x5_at(rows, width, x, window);
                med_row[x] = med;
                residual_row[x] = std::fabs(srow[x] - med);
            }
        }

        // Pass B: 5x5 median of the residual (true local MAD), threshold and replace.
        for (int y = static_cast<int>(y0); y < static_cast<int>(y1); ++y) {
            const float* rows[5];
            for (int r = 0; r < 5; ++r) {
                const int sy = clamp_index(y + r - 2, height);
                const size_t local = static_cast<size_t>(sy - band_top) * band_width;
                rows[r] = scratch.residual.data() + local;
            }
            const size_t local = static_cast<size_t>(y - band_top) * band_width;
            const float* med_row = scratch.med.data() + local;
            const float* residual_row = scratch.residual.data() + local;
            const float* srow = src + static_cast<size_t>(y) * band_width;
            float* drow = target + static_cast<size_t>(y) * band_width;
            for (int x = 0; x < width; ++x) {
                const float local_mad = median5x5_at(rows, width, x, window);
                float thresh = kMadToSigmaScale * local_mad;
                if (thresh < floor_scale) {
                    thresh = floor_scale;
                }
                if (thresh > ceil_scale) {
                    thresh = ceil_scale;
                }
                drow[x] = residual_row[x] > thresh ? med_row[x] : srow[x];
            }
        }
    });

    if (src == dst) {
        std::memcpy(dst, target, total * sizeof(float));
    }
    return 0;
}

}  // namespace openfocus
