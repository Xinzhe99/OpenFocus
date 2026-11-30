#include "background_area.hpp"
#include "thread_pool.hpp"

#include <algorithm>
#include <cmath>
#include <vector>

namespace openfocus {

namespace {

struct AreaTap {
    int64_t source;
    float weight;
};

using AreaAxis = std::vector<std::vector<AreaTap>>;

AreaAxis area_axis(int64_t source, int64_t target) {
    const double scale = 1.0 / (static_cast<double>(target) / source);
    AreaAxis axis(target);
    for (int64_t i = 0; i < target; ++i) {
        const double left = i * scale;
        const double right = left + scale;
        const double width = std::min(scale, source - left);
        const int64_t start = std::min<int64_t>(static_cast<int64_t>(std::ceil(left)), source - 1);
        const int64_t stop = std::min<int64_t>(static_cast<int64_t>(std::floor(right)), source - 1);
        auto& taps = axis[i];
        // INTER_AREA omits overlaps of at most 1e-3 source pixels.
        if (start - left > 1e-3) {
            taps.push_back({start - 1, static_cast<float>((start - left) / width)});
        }
        for (int64_t j = start; j < stop; ++j) {
            taps.push_back({j, static_cast<float>(1.0 / width)});
        }
        if (right - stop > 1e-3) {
            taps.push_back({stop, static_cast<float>(std::min({right - stop, 1.0, width}) / width)});
        }
    }
    return axis;
}

void fractional_area(const uint16_t* image, const bool* mask, const float* gains,
                     int64_t height, int64_t width, float* small, float* coverage, int threads) {
    const auto xs = area_axis(width, width / 4);
    const auto ys = area_axis(height, height / 4);
    parallel_bands(height / 4, 8, threads, [&](int64_t start, int64_t stop) {
        for (int64_t y = start; y < stop; ++y) {
            for (int64_t x = 0; x < width / 4; ++x) {
                float sum[3] = {}, weight = 0;
                for (const auto& yy : ys[y]) {
                    float row[3] = {}, row_weight = 0;
                    for (const auto& xx : xs[x]) {
                        const int64_t i = yy.source * width + xx.source;
                        if (mask && !mask[i]) {
                            continue;
                        }
                        for (int c = 0; c < 3; ++c) {
                            row[c] += (image[3 * i + c] * gains[c]) * xx.weight;
                        }
                        row_weight += xx.weight;
                    }
                    for (int c = 0; c < 3; ++c) {
                        sum[c] += row[c] * yy.weight;
                    }
                    weight += row_weight * yy.weight;
                }
                const int64_t out = y * (width / 4) + x;
                for (int c = 0; c < 3; ++c) {
                    small[3 * out + c] = sum[c];
                }
                if (coverage) {
                    coverage[out] = weight;
                }
            }
        }
    });
}

}  // namespace


void background_area4(const uint16_t* image, const bool* mask, const float* gains,
                      int64_t height, int64_t width, float* small, float* coverage, int threads) {
    if (height % 4 || width % 4) {
        fractional_area(image, mask, gains, height, width, small, coverage, threads);
        return;
    }
    const int64_t out_width = width / 4;
    parallel_bands(height / 4, 8, threads, [&](int64_t start, int64_t stop) {
        for (int64_t y = start; y < stop; ++y) {
            for (int64_t x = 0; x < out_width; ++x) {
                float sum[3] = {};
                int count = 0;
                for (int dy = 0; dy < 4; ++dy) {
                    const int64_t offset = (4 * y + dy) * width + 4 * x;
                    // OpenCV adds each four-pixel row before adding it to the block.
                    float row[3] = {};
                    for (int dx = 0; dx < 4; ++dx) {
                        if (mask && !mask[offset + dx]) {
                            continue;
                        }
                        const uint16_t* pixel = image + 3 * (offset + dx);
                        for (int c = 0; c < 3; ++c) {
                            row[c] += pixel[c] * gains[c];
                        }
                        ++count;
                    }
                    for (int c = 0; c < 3; ++c) {
                        sum[c] += row[c];
                    }
                }
                const int64_t out = y * out_width + x;
                for (int c = 0; c < 3; ++c) {
                    small[3 * out + c] = sum[c] * (1.0f / 16);
                }
                if (coverage) {
                    coverage[out] = count * (1.0f / 16);
                }
            }
        }
    });
}

}  // namespace openfocus
