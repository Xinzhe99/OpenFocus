#include "background_area.hpp"
#include "thread_pool.hpp"

#include <stdexcept>

namespace openfocus {

void background_area4(const uint16_t* image, const bool* mask, const float* gains,
                      int64_t height, int64_t width, float* small, float* coverage, int threads) {
    if (height % 4 || width % 4) {
        throw std::invalid_argument("Auto Background native area reduction requires exact 4x4 blocks");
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
