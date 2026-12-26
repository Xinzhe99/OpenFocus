#include "surface_smooth.hpp"

#include "thread_pool.hpp"
#include "thread_scratch.hpp"

#include <algorithm>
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

}  // namespace openfocus
