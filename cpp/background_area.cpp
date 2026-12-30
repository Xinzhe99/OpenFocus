#include "background_area.hpp"
#include "thread_pool.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <vector>

namespace openfocus {

namespace {

struct AxisMap {
    std::vector<int64_t> i0;
    std::vector<int64_t> i1;
    std::vector<float> w;
};

// OpenCV BORDER_REFLECT donor index: fold with `-p - 1` below zero and
// `2 * len - 1 - p` above the last index, repeating until in range.
inline int reflect_index(int i, int len) {
    if (len <= 1) {
        return 0;
    }
    while (i < 0 || i >= len) {
        if (i < 0) {
            i = -1 - i;
        }
        if (i >= len) {
            i = 2 * len - 1 - i;
        }
    }
    return i;
}

// Separable sliding-window box mean with BORDER_REFLECT. `tmp` holds the
// horizontal pass and must have room for height * width floats.
void box_filter_reflect_f32(const float* src, float* dst, float* tmp,
                             int32_t height, int32_t width, int32_t r,
                             int32_t num_threads) {
    if (height <= 0 || width <= 0) {
        return;
    }
    const int radius = std::max(r, 0);
    if (radius == 0) {
        std::memcpy(dst, src, static_cast<size_t>(height) * static_cast<size_t>(width) * sizeof(float));
        return;
    }
    const int64_t kernel = 2 * static_cast<int64_t>(radius) + 1;
    if (kernel > std::numeric_limits<int>::max()) {
        throw std::invalid_argument("guided filter radius is too large");
    }
    const double inv_kernel = 1.0 / static_cast<double>(kernel);

    parallel_bands(height, 32, num_threads, [&](int64_t y_start, int64_t y_stop) {
        for (int64_t y = y_start; y < y_stop; ++y) {
            const float* row = src + y * width;
            float* out_row = tmp + y * width;
            double sum = 0.0;
            for (int dx = -radius; dx <= radius; ++dx) {
                sum += static_cast<double>(row[reflect_index(dx, width)]);
            }
            out_row[0] = static_cast<float>(sum * inv_kernel);
            for (int x = 1; x < width; ++x) {
                sum += static_cast<double>(row[reflect_index(x + radius, width)]);
                sum -= static_cast<double>(row[reflect_index(x - radius - 1, width)]);
                out_row[x] = static_cast<float>(sum * inv_kernel);
            }
        }
    });

    parallel_bands(width, 64, num_threads, [&](int64_t x_start, int64_t x_stop) {
        const int64_t span = x_stop - x_start;
        std::vector<double> sums(static_cast<size_t>(span), 0.0);
        for (int dy = -radius; dy <= radius; ++dy) {
            const int sy = reflect_index(dy, height);
            const float* row = tmp + static_cast<int64_t>(sy) * width;
            for (int64_t x = x_start; x < x_stop; ++x) {
                sums[static_cast<size_t>(x - x_start)] += static_cast<double>(row[x]);
            }
        }
        for (int y = 0; y < height; ++y) {
            float* out_row = dst + static_cast<int64_t>(y) * width;
            for (int64_t x = x_start; x < x_stop; ++x) {
                out_row[x] = static_cast<float>(sums[static_cast<size_t>(x - x_start)] * inv_kernel);
            }
            if (y + 1 < height) {
                const int add_row = reflect_index(y + 1 + radius, height);
                const int sub_row = reflect_index(y - radius, height);
                const float* add_ptr = tmp + static_cast<int64_t>(add_row) * width;
                const float* sub_ptr = tmp + static_cast<int64_t>(sub_row) * width;
                for (int64_t x = x_start; x < x_stop; ++x) {
                    sums[static_cast<size_t>(x - x_start)] +=
                        static_cast<double>(add_ptr[x]) - static_cast<double>(sub_ptr[x]);
                }
            }
        }
    });
}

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

void guided_filter_color_cpp(const float* I_rgb, const float* p, float* out,
                             int32_t height, int32_t width, int32_t r, float eps,
                             int32_t num_threads) {
    if (height <= 0 || width <= 0) {
        return;
    }
    if (r < 0 || (static_cast<int64_t>(r) * 2 + 1) > std::numeric_limits<int>::max()) {
        throw std::invalid_argument("guided filter radius is out of range");
    }
    const int64_t count = static_cast<int64_t>(height) * width;
    const size_t n = static_cast<size_t>(count);
    std::vector<float> m0(n), m1(n), m2(n), mp(n);
    std::vector<float> a0(n), a1(n), a2(n);
    std::vector<float> v00(n), v01(n), v02(n), v11(n), v12(n), v22(n);
    std::vector<float> work(n), tmp(n);

    auto box = [&](const float* src, float* dst) {
        box_filter_reflect_f32(src, dst, tmp.data(), height, width, r, num_threads);
    };
    auto load_channel = [&](int c) {
        for (int64_t i = 0; i < count; ++i) {
            work[static_cast<size_t>(i)] = I_rgb[3 * i + c];
        }
    };

    load_channel(0);
    box(work.data(), m0.data());
    load_channel(1);
    box(work.data(), m1.data());
    load_channel(2);
    box(work.data(), m2.data());
    box(p, mp.data());

    // Covariances in float32 buffers: cov(I_c, p) for the three channels and
    // the symmetric covariance matrix of the guide.
    auto covariance = [&](int ci, int cj, const float* mi, const float* mj,
                          float* dst, float diag_eps) {
        if (cj < 0) {
            for (int64_t i = 0; i < count; ++i) {
                work[static_cast<size_t>(i)] = I_rgb[3 * i + ci] * p[i];
            }
        } else {
            for (int64_t i = 0; i < count; ++i) {
                work[static_cast<size_t>(i)] = I_rgb[3 * i + ci] * I_rgb[3 * i + cj];
            }
        }
        box(work.data(), dst);
        if (diag_eps != 0.0f) {
            for (int64_t i = 0; i < count; ++i) {
                const size_t idx = static_cast<size_t>(i);
                dst[idx] = (dst[idx] - mi[idx] * mj[idx]) + diag_eps;
            }
        } else {
            for (int64_t i = 0; i < count; ++i) {
                const size_t idx = static_cast<size_t>(i);
                dst[idx] = dst[idx] - mi[idx] * mj[idx];
            }
        }
    };

    covariance(0, -1, m0.data(), mp.data(), a0.data(), 0.0f);
    covariance(1, -1, m1.data(), mp.data(), a1.data(), 0.0f);
    covariance(2, -1, m2.data(), mp.data(), a2.data(), 0.0f);
    covariance(0, 0, m0.data(), m0.data(), v00.data(), eps);
    covariance(0, 1, m0.data(), m1.data(), v01.data(), 0.0f);
    covariance(0, 2, m0.data(), m2.data(), v02.data(), 0.0f);
    covariance(1, 1, m1.data(), m1.data(), v11.data(), eps);
    covariance(1, 2, m1.data(), m2.data(), v12.data(), 0.0f);
    covariance(2, 2, m2.data(), m2.data(), v22.data(), eps);

    // Solve the 3x3 symmetric system in double precision, overwriting the
    // cov(I_c, p) buffers with a0, a1, a2 and the p mean with b.
    parallel_bands(height, 64, num_threads, [&](int64_t y_start, int64_t y_stop) {
        for (int64_t y = y_start; y < y_stop; ++y) {
            for (int64_t x = 0; x < width; ++x) {
                const size_t idx = static_cast<size_t>(y * width + x);
                const double u00 = static_cast<double>(v00[idx]);
                const double u01 = static_cast<double>(v01[idx]);
                const double u02 = static_cast<double>(v02[idx]);
                const double u11 = static_cast<double>(v11[idx]);
                const double u12 = static_cast<double>(v12[idx]);
                const double u22 = static_cast<double>(v22[idx]);
                const double r0 = static_cast<double>(a0[idx]);
                const double r1 = static_cast<double>(a1[idx]);
                const double r2 = static_cast<double>(a2[idx]);
                const double k00 = u11 * u22 - u12 * u12;
                const double k01 = u02 * u12 - u01 * u22;
                const double k02 = u01 * u12 - u02 * u11;
                const double k11 = u00 * u22 - u02 * u02;
                const double k12 = u01 * u02 - u00 * u12;
                const double k22 = u00 * u11 - u01 * u01;
                const double det = u00 * k00 + u01 * k01 + u02 * k02;
                const double inv_det = det != 0.0 ? 1.0 / det : 0.0;
                const float x0 = static_cast<float>((k00 * r0 + k01 * r1 + k02 * r2) * inv_det);
                const float x1 = static_cast<float>((k01 * r0 + k11 * r1 + k12 * r2) * inv_det);
                const float x2 = static_cast<float>((k02 * r0 + k12 * r1 + k22 * r2) * inv_det);
                a0[idx] = x0;
                a1[idx] = x1;
                a2[idx] = x2;
                float b = mp[idx] - x0 * m0[idx];
                b -= x1 * m1[idx];
                b -= x2 * m2[idx];
                mp[idx] = b;
            }
        }
    });

    // Final pass: reuse `work` as the single box-mean scratch buffer and
    // accumulate out = box(a0)*I0 + box(a1)*I1 + box(a2)*I2 + box(b).
    auto accumulate = [&](int channel, bool first) {
        parallel_bands(height, 64, num_threads, [&](int64_t y_start, int64_t y_stop) {
            for (int64_t y = y_start; y < y_stop; ++y) {
                const int64_t base = y * width;
                for (int64_t x = 0; x < width; ++x) {
                    const int64_t idx = base + x;
                    const float value = work[static_cast<size_t>(idx)] * I_rgb[3 * idx + channel];
                    out[idx] = first ? value : out[idx] + value;
                }
            }
        });
    };
    box(a0.data(), work.data());
    accumulate(0, true);
    box(a1.data(), work.data());
    accumulate(1, false);
    box(a2.data(), work.data());
    accumulate(2, false);
    box(mp.data(), work.data());
    parallel_bands(height, 64, num_threads, [&](int64_t y_start, int64_t y_stop) {
        for (int64_t y = y_start; y < y_stop; ++y) {
            const int64_t base = y * width;
            for (int64_t x = 0; x < width; ++x) {
                out[base + x] += work[static_cast<size_t>(base + x)];
            }
        }
    });
}

void background_reduce_energy_f32_cpp(const float* energy, int32_t frames, int32_t height,
                                      int32_t width, int32_t y_start, int32_t y_stop,
                                      float* peak, float* median, void* indices,
                                      bool indices_u16, int32_t num_threads) {
    if (frames <= 0 || height <= 0 || width <= 0) {
        return;
    }
    if (!indices_u16 && frames > 256) {
        throw std::invalid_argument("frame index map uint8 cannot hold more than 256 frames");
    }
    if (indices_u16 && frames > 65536) {
        throw std::invalid_argument("frame index map uint16 cannot hold more than 65536 frames");
    }
    const int32_t y0 = std::max<int32_t>(0, y_start);
    const int32_t y1 = std::min<int32_t>(height, y_stop < 0 ? height : y_stop);
    if (y0 >= y1) {
        return;
    }
    const size_t plane = static_cast<size_t>(height) * static_cast<size_t>(width);
    const size_t row_elems = static_cast<size_t>(width);
    const int32_t rows = y1 - y0;
    parallel_bands(rows, 32, num_threads, [&](int64_t r_start, int64_t r_stop) {
        std::vector<float> vals(static_cast<size_t>(frames));
        for (int64_t r = r_start; r < r_stop; ++r) {
            const int32_t y = y0 + static_cast<int32_t>(r);
            const size_t base = static_cast<size_t>(y) * row_elems;
            for (int32_t x = 0; x < width; ++x) {
                const size_t pix = base + static_cast<size_t>(x);
                float best_val = energy[pix];
                int32_t best_idx = 0;
                vals[0] = best_val;
                for (int32_t f = 1; f < frames; ++f) {
                    const float v = energy[static_cast<size_t>(f) * plane + pix];
                    vals[static_cast<size_t>(f)] = v;
                    if (v > best_val) {
                        best_val = v;
                        best_idx = f;
                    }
                }
                const int32_t mid = frames / 2;
                std::nth_element(vals.begin(), vals.begin() + mid, vals.end());
                float med = vals[static_cast<size_t>(mid)];
                if ((frames & 1) == 0) {
                    const float lower = *std::max_element(vals.begin(), vals.begin() + mid);
                    med = 0.5f * (lower + med);
                }
                peak[pix] = best_val;
                median[pix] = med;
                if (indices_u16) {
                    static_cast<uint16_t*>(indices)[pix] = static_cast<uint16_t>(best_idx);
                } else {
                    static_cast<uint8_t*>(indices)[pix] = static_cast<uint8_t>(best_idx);
                }
            }
        }
    });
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
