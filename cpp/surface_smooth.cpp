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

// Median of 25 floats (index 12 of the sorted window). Insertion sort with
// early exits keeps the window in registers and avoids allocation.
inline float median25(const float* v) noexcept {
    float a[25];
    for (int i = 0; i < 25; ++i) {
        const float val = v[i];
        int j = i;
        while (j > 0 && a[j - 1] > val) {
            a[j] = a[j - 1];
            --j;
        }
        a[j] = val;
    }
    return a[12];
}

inline void gather_window25(const float* const rows[5], int x, int width, float* out) noexcept {
    const int xm2 = x < 2 ? 0 : x - 2;
    const int xm1 = x < 1 ? 0 : x - 1;
    const int xp1 = x + 1 >= width ? width - 1 : x + 1;
    const int xp2 = x + 2 >= width ? width - 1 : x + 2;
    int t = 0;
    for (int r = 0; r < 5; ++r) {
        const float* row = rows[r];
        out[t++] = row[xm2];
        out[t++] = row[xm1];
        out[t++] = row[x];
        out[t++] = row[xp1];
        out[t++] = row[xp2];
    }
}

}  // namespace

int32_t of_surface_despike_5x5(const float* in, float* out, int32_t height, int32_t width,
                               float floor_scale, float ceil_scale, float mad_mult,
                               int32_t num_threads) {
    if (height <= 0 || width <= 0 || in == nullptr || out == nullptr) {
        return -1;
    }
    const size_t total = static_cast<size_t>(height) * static_cast<size_t>(width);
    if (height < 5 || width < 5) {
        std::memcpy(out, in, total * sizeof(float));
        return 0;
    }

    std::vector<float> med5(total);
    std::vector<float> residual(total);

    // Pass A: local 5x5 median and |in - med5| residual.
    parallel_bands(height, 16, num_threads, [&](int64_t y0, int64_t y1) {
        for (int64_t yy = y0; yy < y1; ++yy) {
            const int y = static_cast<int>(yy);
            const float* rows[5];
            for (int dy = -2; dy <= 2; ++dy) {
                rows[dy + 2] = in + static_cast<size_t>(clamp_index(y + dy, height)) * width;
            }
            const float* inrow = in + static_cast<size_t>(y) * width;
            float* mrow = med5.data() + static_cast<size_t>(y) * width;
            float* rrow = residual.data() + static_cast<size_t>(y) * width;
            float v[25];
            for (int x = 0; x < width; ++x) {
                gather_window25(rows, x, width, v);
                const float m = median25(v);
                mrow[x] = m;
                rrow[x] = std::fabs(inrow[x] - m);
            }
        }
    });

    // Pass B: 5x5 median of the residual (local MAD) and outlier replacement.
    parallel_bands(height, 16, num_threads, [&](int64_t y0, int64_t y1) {
        for (int64_t yy = y0; yy < y1; ++yy) {
            const int y = static_cast<int>(yy);
            const float* rows[5];
            for (int dy = -2; dy <= 2; ++dy) {
                rows[dy + 2] =
                    residual.data() + static_cast<size_t>(clamp_index(y + dy, height)) * width;
            }
            const float* inrow = in + static_cast<size_t>(y) * width;
            const float* mrow = med5.data() + static_cast<size_t>(y) * width;
            const float* rrow = residual.data() + static_cast<size_t>(y) * width;
            float* orow = out + static_cast<size_t>(y) * width;
            float v[25];
            for (int x = 0; x < width; ++x) {
                gather_window25(rows, x, width, v);
                const float local_mad = median25(v);
                float thresh = mad_mult * local_mad;
                if (thresh < floor_scale) {
                    thresh = floor_scale;
                } else if (thresh > ceil_scale) {
                    thresh = ceil_scale;
                }
                orow[x] = rrow[x] > thresh ? mrow[x] : inrow[x];
            }
        }
    });
    return 0;
}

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

    // OpenCV createGaussianKernels: CV_32F ksize = cvRound(sigma*8 + 1) | 1.
    long long ksize_ll = std::lrint(static_cast<double>(sigma) * 8.0 + 1.0);
    if (ksize_ll < 1) {
        ksize_ll = 1;
    }
    if (ksize_ll > 1000001LL) {
        return -1;
    }
    int ksize = static_cast<int>(ksize_ll) | 1;
    const int radius = ksize / 2;

    std::vector<float> weights(static_cast<size_t>(ksize));
    {
        std::vector<double> raw(static_cast<size_t>(ksize));
        const double sd = static_cast<double>(sigma);
        const double scale2 = -0.5 / (sd * sd);
        double sum = 0.0;
        for (int i = 0; i < ksize; ++i) {
            const double x = static_cast<double>(i) - 0.5 * (ksize - 1);
            const double t = std::exp(x * x * scale2);
            raw[static_cast<size_t>(i)] = t;
            sum += t;
        }
        const double inv = 1.0 / sum;
        for (int i = 0; i < ksize; ++i) {
            weights[static_cast<size_t>(i)] = static_cast<float>(raw[static_cast<size_t>(i)] * inv);
        }
    }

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
