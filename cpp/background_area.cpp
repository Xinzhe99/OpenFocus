#include "background_area.hpp"
#include "thread_pool.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <vector>

namespace openfocus {

namespace {

struct AxisMap {
    std::vector<int64_t> i0;
    std::vector<int64_t> i1;
    std::vector<float> w;
};

AxisMap build_axis_map(int64_t src, int64_t dst) {
    AxisMap map;
    map.i0.resize(static_cast<size_t>(dst));
    map.i1.resize(static_cast<size_t>(dst));
    map.w.resize(static_cast<size_t>(dst));
    const double max_src = static_cast<double>(std::max<int64_t>(src - 1, 0));
    const double scale = static_cast<double>(src) / static_cast<double>(dst);
    for (int64_t x = 0; x < dst; ++x) {
        const double s = std::min(std::max((static_cast<double>(x) + 0.5) * scale - 0.5, 0.0), max_src);
        const int64_t x0 = static_cast<int64_t>(std::floor(s));
        const int64_t x1 = std::min(x0 + 1, src - 1);
        map.i0[static_cast<size_t>(x)] = x0;
        map.i1[static_cast<size_t>(x)] = x1;
        map.w[static_cast<size_t>(x)] = static_cast<float>(s - static_cast<double>(x0));
    }
    return map;
}

}  // namespace

void background_peel(const uint8_t* mask, const uint8_t* known, uint8_t* out,
                     int64_t height, int64_t width, int depth) {
    if (height <= 0 || width <= 0) return;
    const int64_t n = height * width;
    if (depth <= 0) {
        for (int64_t p = 0; p < n; ++p) out[p] = mask[p] ? 1 : 0;
        return;
    }
    std::vector<uint8_t> outside(static_cast<size_t>(n));
    for (int64_t p = 0; p < n; ++p) outside[static_cast<size_t>(p)] = mask[p] ? 0 : 1;

    static constexpr int64_t kDirs8[8][2] = {
        {-1, -1}, {-1, 0}, {-1, 1}, {0, -1}, {0, 1}, {1, -1}, {1, 0}, {1, 1}};
    static constexpr int64_t kDirs4[4][2] = {{-1, 0}, {1, 0}, {0, -1}, {0, 1}};

    std::vector<int64_t> cur, prev, next;
    for (int64_t y = 0; y < height; ++y) {
        for (int64_t x = 0; x < width; ++x) {
            const int64_t p = y * width + x;
            if (!outside[static_cast<size_t>(p)]) continue;
            bool boundary = false;
            for (int k = 0; k < 8 && !boundary; ++k) {
                const int64_t ny = y + kDirs8[k][0], nx = x + kDirs8[k][1];
                if (ny < 0 || ny >= height || nx < 0 || nx >= width) continue;
                const int64_t q = ny * width + nx;
                if (!outside[static_cast<size_t>(q)] && !known[q]) boundary = true;
            }
            if (boundary) cur.push_back(p);
        }
    }

    auto expand = [&](const std::vector<int64_t>& src, const int64_t (*dirs)[2], int count) {
        for (int64_t p : src) {
            const int64_t y = p / width, x = p - y * width;
            for (int k = 0; k < count; ++k) {
                const int64_t ny = y + dirs[k][0], nx = x + dirs[k][1];
                if (ny < 0 || ny >= height || nx < 0 || nx >= width) continue;
                const int64_t q = ny * width + nx;
                if (!outside[static_cast<size_t>(q)] && !known[q]) {
                    outside[static_cast<size_t>(q)] = 1;
                    next.push_back(q);
                }
            }
        }
    };

    for (int step = 0; step < depth; ++step) {
        next.clear();
        if ((step & 1) == 0) {
            expand(cur, kDirs8, 8);
            expand(prev, kDirs8, 8);
        } else {
            expand(cur, kDirs4, 4);
        }
        if (step == 0) {
            for (int64_t p = 0; p < n; ++p) {
                if (known[p]) outside[static_cast<size_t>(p)] = 0;
            }
        }
        if (next.empty() && (step & 1) == 0) break;
        prev.swap(cur);
        cur.swap(next);
        next.clear();
    }

    for (int64_t p = 0; p < n; ++p) out[p] = outside[static_cast<size_t>(p)] ? 0 : 1;
}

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

void background_add_offsets(const float* image, const float* coarse, const float* real_offset,
                            const float* dist, const float* width_map, float* out,
                            int64_t height, int64_t width, int64_t small_h, int64_t small_w,
                            int64_t real_h, int64_t real_w, int threads) {
    if (height <= 0 || width <= 0 || small_h <= 0 || small_w <= 0 || real_h <= 0 || real_w <= 0) {
        return;
    }
    const AxisMap small_x = build_axis_map(small_w, width);
    const AxisMap real_x = build_axis_map(real_w, width);
    const double small_max = static_cast<double>(std::max<int64_t>(small_h - 1, 0));
    const double small_scale = static_cast<double>(small_h) / static_cast<double>(height);
    const double real_max = static_cast<double>(std::max<int64_t>(real_h - 1, 0));
    const double real_scale = static_cast<double>(real_h) / static_cast<double>(height);
    parallel_bands(height, 32, threads, [&](int64_t start, int64_t stop) {
        for (int64_t y = start; y < stop; ++y) {
            double sy = (static_cast<double>(y) + 0.5) * small_scale - 0.5;
            sy = std::min(std::max(sy, 0.0), small_max);
            const int64_t sy0 = static_cast<int64_t>(std::floor(sy));
            const int64_t sy1 = std::min(sy0 + 1, small_h - 1);
            const float wy = static_cast<float>(sy - static_cast<double>(sy0));
            const float wy0 = 1.0f - wy;
            double ry = (static_cast<double>(y) + 0.5) * real_scale - 0.5;
            ry = std::min(std::max(ry, 0.0), real_max);
            const int64_t ry0 = static_cast<int64_t>(std::floor(ry));
            const int64_t ry1 = std::min(ry0 + 1, real_h - 1);
            const float wy_r = static_cast<float>(ry - static_cast<double>(ry0));
            const float wy_r0 = 1.0f - wy_r;
            const float* c0 = coarse + sy0 * small_w * 3;
            const float* c1 = coarse + sy1 * small_w * 3;
            const float* r0 = real_offset + ry0 * real_w * 3;
            const float* r1 = real_offset + ry1 * real_w * 3;
            for (int64_t x = 0; x < width; ++x) {
                const int64_t p = y * width + x;
                const int64_t sx0 = small_x.i0[static_cast<size_t>(x)] * 3;
                const int64_t sx1 = small_x.i1[static_cast<size_t>(x)] * 3;
                const float wx = small_x.w[static_cast<size_t>(x)];
                const float wx0 = 1.0f - wx;
                const int64_t rx0 = real_x.i0[static_cast<size_t>(x)] * 3;
                const int64_t rx1 = real_x.i1[static_cast<size_t>(x)] * 3;
                const float rxw = real_x.w[static_cast<size_t>(x)];
                const float rxw0 = 1.0f - rxw;
                const float wm = width_map[p];
                const float threshold = 0.6f * wm;
                float t;
                if (wm <= 0.0f) {
                    t = dist[p] >= threshold ? 1.0f : 0.0f;
                } else {
                    t = (dist[p] - threshold) / (0.4f * wm);
                    t = std::min(std::max(t, 0.0f), 1.0f);
                }
                const float keep = t * t * (3.0f - 2.0f * t);
                const float* src = image + 3 * p;
                float* dst = out + 3 * p;
                for (int k = 0; k < 3; ++k) {
                    const float c = (c0[sx0 + k] * wx0 + c0[sx1 + k] * wx) * wy0
                                  + (c1[sx0 + k] * wx0 + c1[sx1 + k] * wx) * wy;
                    const float r = (r0[rx0 + k] * rxw0 + r0[rx1 + k] * rxw) * wy_r0
                                  + (r1[rx0 + k] * rxw0 + r1[rx1 + k] * rxw) * wy_r;
                    dst[k] = src[k] + c + (r - c) * keep;
                }
            }
        }
    });
}

}
