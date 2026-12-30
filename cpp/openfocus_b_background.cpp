#include "openfocus_ab.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <thread>
#include <vector>

#include "thread_pool.hpp"

namespace openfocus {

namespace {

int bg_reflect101(int i, int n) {
    if (n <= 1) {
        return 0;
    }
    while (i < 0 || i >= n) {
        if (i < 0) {
            i = -i;
        } else {
            i = 2 * n - 2 - i;
        }
    }
    return i;
}

int bg_blur_radius(float sigma) {
    const double s = std::max(0.3, static_cast<double>(sigma));
    const int ksize = static_cast<int>(std::lround(s * 8.0 + 1.0)) | 1;
    return std::max(1, ksize / 2);
}

std::vector<float> bg_gaussian_weights(float sigma, int radius) {
    const double s = std::max(1e-4, static_cast<double>(sigma));
    std::vector<float> weights(static_cast<size_t>(2 * radius + 1));
    double total = 0.0;
    for (int k = -radius; k <= radius; ++k) {
        const double q = static_cast<double>(k) / s;
        const double v = std::exp(-0.5 * q * q);
        weights[static_cast<size_t>(k + radius)] = static_cast<float>(v);
        total += v;
    }
    for (float& v : weights) {
        v = static_cast<float>(static_cast<double>(v) / total);
    }
    return weights;
}

void blur_horiz_row(const float* __restrict__ src, float* __restrict__ dst,
                    int w, const float* __restrict__ w_mid, int radius) {
    const int left_end = std::min(w, radius);
    const int right_start = std::max(left_end, w - radius);
    for (int x = 0; x < left_end; ++x) {
        float sum = 0.0f;
        for (int k = -radius; k <= radius; ++k) {
            sum += src[bg_reflect101(x + k, w)] * w_mid[k];
        }
        dst[x] = sum;
    }
    if (radius == 4) {
        const float w0 = w_mid[0];
        const float w1 = w_mid[1];
        const float w2 = w_mid[2];
        const float w3 = w_mid[3];
        const float w4 = w_mid[4];
        for (int x = left_end; x < right_start; ++x) {
            const float* p = src + x;
            dst[x] = p[0] * w0
                   + (p[-1] + p[1]) * w1
                   + (p[-2] + p[2]) * w2
                   + (p[-3] + p[3]) * w3
                   + (p[-4] + p[4]) * w4;
        }
    } else {
        for (int x = left_end; x < right_start; ++x) {
            const float* p = src + x;
            float sum = p[0] * w_mid[0];
            for (int k = 1; k <= radius; ++k) {
                sum += (p[-k] + p[k]) * w_mid[k];
            }
            dst[x] = sum;
        }
    }
    for (int x = right_start; x < w; ++x) {
        float sum = 0.0f;
        for (int k = -radius; k <= radius; ++k) {
            sum += src[bg_reflect101(x + k, w)] * w_mid[k];
        }
        dst[x] = sum;
    }
}

void blur_sep_f32(const float* src, float* dst, int h, int w, float sigma, int threads) {
    if (h <= 0 || w <= 0) {
        return;
    }
    const int radius = bg_blur_radius(sigma);
    const std::vector<float> weights = bg_gaussian_weights(sigma, radius);
    const float* w_mid = weights.data() + radius;
    std::vector<float> temp(static_cast<size_t>(h) * w);
    const int use_threads = (static_cast<int64_t>(h) * w >= 65536) ? threads : 1;
    parallel_bands(static_cast<int64_t>(h), 32, use_threads, [&](int64_t y0, int64_t y1) {
        for (int64_t y = y0; y < y1; ++y) {
            blur_horiz_row(src + static_cast<size_t>(y) * w,
                           temp.data() + static_cast<size_t>(y) * w, w, w_mid, radius);
        }
    });
    parallel_bands(static_cast<int64_t>(h), 32, use_threads, [&](int64_t y0, int64_t y1) {
        for (int64_t y = y0; y < y1; ++y) {
            float* __restrict__ out = dst + static_cast<size_t>(y) * w;
            const float* __restrict__ center = temp.data() + static_cast<size_t>(y) * w;
            const float wc = w_mid[0];
            for (int x = 0; x < w; ++x) {
                out[x] = center[x] * wc;
            }
            for (int k = 1; k <= radius; ++k) {
                const float wk = w_mid[k];
                const float* __restrict__ rp =
                    temp.data() + static_cast<size_t>(bg_reflect101(static_cast<int>(y) - k, h)) * w;
                const float* __restrict__ rn =
                    temp.data() + static_cast<size_t>(bg_reflect101(static_cast<int>(y) + k, h)) * w;
                for (int x = 0; x < w; ++x) {
                    out[x] += (rp[x] + rn[x]) * wk;
                }
            }
        }
    });
}

float half_bits_to_f32(uint16_t h) {
    const uint32_t sign = static_cast<uint32_t>(h >> 15) << 31;
    const uint32_t exp = (h >> 10) & 0x1Fu;
    const uint32_t mant = h & 0x03FFu;
    uint32_t bits = 0;
    if (exp == 0) {
        if (mant == 0) {
            bits = sign;
        } else {
            uint32_t m = mant;
            int32_t e = -14;
            while ((m & 0x0400u) == 0) {
                m <<= 1;
                --e;
            }
            m &= 0x03FFu;
            bits = sign | (static_cast<uint32_t>(e + 127) << 23) | (m << 13);
        }
    } else if (exp == 31) {
        bits = sign | 0x7F800000u | (mant << 13);
    } else {
        bits = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float out = 0.0f;
    std::memcpy(&out, &bits, sizeof(float));
    return out;
}

const std::array<float, 65536>& f16_lut() {
    static const std::array<float, 65536> table = []() {
        std::array<float, 65536> arr{};
        for (uint32_t i = 0; i < 65536; ++i) {
            arr[i] = half_bits_to_f32(static_cast<uint16_t>(i));
        }
        return arr;
    }();
    return table;
}

}  // namespace

int32_t of_b_bg_measure_plane_cpp(
    const void* plane, bool is_u16, const float* look_lut65536,
    int32_t plane_h, int32_t plane_w, int32_t plane_stride,
    int32_t grid_h, int32_t grid_w,
    int32_t reduce, int32_t cell,
    float scale, float sigma_fine, float sigma_med,
    float* out_fine_f32, float* out_med_f32, uint16_t* out_gray_u16,
    int32_t num_threads
) {
    if (plane_h <= 0 || plane_w <= 0 || plane_stride < plane_w || grid_h <= 0 || grid_w <= 0
        || reduce <= 0 || cell <= 0) {
        return 0;
    }
    if (plane == nullptr || out_fine_f32 == nullptr || out_med_f32 == nullptr || out_gray_u16 == nullptr) {
        return 0;
    }
    const int gh = grid_h;
    const int gw = grid_w;
    const int size = reduce * cell;
    const int rh = gh * cell;
    const int rw = gw * cell;
    const int fine_rows = std::min(plane_h, gh * size);
    const int fine_cols = std::min(plane_w, gw * size);
    std::vector<float> fine_grid(static_cast<size_t>(gh) * gw, 0.0f);
    std::vector<float> reduced(static_cast<size_t>(rh) * rw, 0.0f);

    int threads = 1;
    if (static_cast<int64_t>(plane_h) * plane_w >= 65536) {
        threads = num_threads > 0
            ? num_threads
            : static_cast<int>(std::thread::hardware_concurrency());
        threads = std::max(1, threads);
    }

    const float sigma_plane = 1.0f;
    const int radius = bg_blur_radius(sigma_plane);  // 4
    const int ring = 2 * radius + 1;                 // 9
    const std::vector<float> weights = bg_gaussian_weights(sigma_plane, radius);
    const float* w_mid = weights.data() + radius;
    const float inv_fine = 1.0f / (static_cast<float>(size) * size);
    const float inv_reduce = 1.0f / (static_cast<float>(reduce) * reduce);

    parallel_bands(static_cast<int64_t>(gh), 8, threads, [&](int64_t gy0, int64_t gy1) {
        const int y_begin = static_cast<int>(gy0) * size;
        const int y_end = std::min(fine_rows, static_cast<int>(gy1) * size);
        if (y_begin >= y_end) {
            return;
        }
        std::vector<float> raw_ring(static_cast<size_t>(ring) * plane_w);
        std::vector<float> hblur_ring(static_cast<size_t>(ring) * plane_w);
        std::vector<int> slot_row(static_cast<size_t>(ring), -1);
        std::vector<float> sq_row(static_cast<size_t>(fine_cols));
        const float* rowp[9];

        auto ensure_row = [&](int row) -> int {
            const int slot = row % ring;
            if (slot_row[static_cast<size_t>(slot)] == row) {
                return slot;
            }
            slot_row[static_cast<size_t>(slot)] = row;
            float* raw = raw_ring.data() + static_cast<size_t>(slot) * plane_w;
            const size_t base = static_cast<size_t>(row) * plane_stride;
            if (is_u16) {
                const uint16_t* src = static_cast<const uint16_t*>(plane) + base;
                if (look_lut65536 != nullptr) {
                    for (int x = 0; x < plane_w; ++x) {
                        raw[x] = look_lut65536[src[x]];
                    }
                } else {
                    for (int x = 0; x < plane_w; ++x) {
                        raw[x] = static_cast<float>(src[x]);
                    }
                }
            } else {
                const float* src = static_cast<const float*>(plane) + base;
                for (int x = 0; x < plane_w; ++x) {
                    float v = src[x];
                    if (std::isnan(v) || v < 0.0f) {
                        v = 0.0f;
                    } else if (v > 65535.0f) {
                        v = 65535.0f;
                    }
                    if (look_lut65536 != nullptr) {
                        int idx = static_cast<int>(std::nearbyintf(v));
                        idx = std::min(65535, std::max(0, idx));
                        v = look_lut65536[idx];
                    }
                    raw[x] = v;
                }
            }
            float* hb = hblur_ring.data() + static_cast<size_t>(slot) * plane_w;
            blur_horiz_row(raw, hb, plane_w, w_mid, radius);
            return slot;
        };

        const float w0 = w_mid[0];
        const float w1 = w_mid[1];
        const float w2 = w_mid[2];
        const float w3 = w_mid[3];
        const float w4 = w_mid[4];

        for (int y = y_begin; y < y_end; ++y) {
            const int center_slot = ensure_row(y);
            const float* __restrict__ raw_y = raw_ring.data() + static_cast<size_t>(center_slot) * plane_w;
            rowp[4] = hblur_ring.data() + static_cast<size_t>(center_slot) * plane_w;
            for (int k = 1; k <= 4; ++k) {
                const int sp = ensure_row(bg_reflect101(y - k, plane_h));
                const int sn = ensure_row(bg_reflect101(y + k, plane_h));
                rowp[4 - k] = hblur_ring.data() + static_cast<size_t>(sp) * plane_w;
                rowp[4 + k] = hblur_ring.data() + static_cast<size_t>(sn) * plane_w;
            }
            const float* __restrict__ r0 = rowp[4];
            const float* __restrict__ rm1 = rowp[3];
            const float* __restrict__ rp1 = rowp[5];
            const float* __restrict__ rm2 = rowp[2];
            const float* __restrict__ rp2 = rowp[6];
            const float* __restrict__ rm3 = rowp[1];
            const float* __restrict__ rp3 = rowp[7];
            const float* __restrict__ rm4 = rowp[0];
            const float* __restrict__ rp4 = rowp[8];
            float* __restrict__ sq = sq_row.data();
            for (int x = 0; x < fine_cols; ++x) {
                const float blur1 = r0[x] * w0
                                  + (rm1[x] + rp1[x]) * w1
                                  + (rm2[x] + rp2[x]) * w2
                                  + (rm3[x] + rp3[x]) * w3
                                  + (rm4[x] + rp4[x]) * w4;
                const float d = raw_y[x] - blur1;
                sq[x] = d * d;
            }
            float* fg_row = fine_grid.data() + static_cast<size_t>(y / size) * gw;
            float* red_row = reduced.data() + static_cast<size_t>(y / reduce) * rw;
            for (int gx = 0; gx < gw; ++gx) {
                const int x0 = gx * size;
                const int x1 = std::min(fine_cols, x0 + size);
                float fg_acc = 0.0f;
                for (int x = x0; x < x1; ++x) {
                    fg_acc += sq[x];
                }
                fg_row[gx] += fg_acc;
            }
            if (reduce == 1) {
                for (int x = 0; x < fine_cols; ++x) {
                    red_row[x] += raw_y[x];
                }
            } else if (reduce == 2) {
                for (int rx = 0; rx < rw; ++rx) {
                    red_row[rx] += raw_y[2 * rx] + raw_y[2 * rx + 1];
                }
            } else {
                for (int rx = 0; rx < rw; ++rx) {
                    const int x0 = rx * reduce;
                    const int x1 = std::min(fine_cols, x0 + reduce);
                    float r_acc = 0.0f;
                    for (int x = x0; x < x1; ++x) {
                        r_acc += raw_y[x];
                    }
                    red_row[rx] += r_acc;
                }
            }
        }
        for (int64_t gy = gy0; gy < gy1; ++gy) {
            float* fg_row = fine_grid.data() + static_cast<size_t>(gy) * gw;
            for (int gx = 0; gx < gw; ++gx) {
                fg_row[gx] *= inv_fine;
            }
        }
        const int ry0 = static_cast<int>(gy0) * cell;
        const int ry1 = static_cast<int>(gy1) * cell;
        for (int ry = ry0; ry < ry1; ++ry) {
            float* red_row = reduced.data() + static_cast<size_t>(ry) * rw;
            for (int rx = 0; rx < rw; ++rx) {
                red_row[rx] *= inv_reduce;
            }
        }
    });

    const float sigma1 = 1.5f * scale;
    const float sigma2 = 3.0f * scale;
    const int r1 = bg_blur_radius(sigma1);
    const int r2 = bg_blur_radius(sigma2);
    const int r_max = std::max(r1, r2);
    const int med_ring = 2 * r_max + 1;
    const std::vector<float> w1_vec = bg_gaussian_weights(sigma1, r1);
    const std::vector<float> w2_vec = bg_gaussian_weights(sigma2, r2);
    const float* w1_mid = w1_vec.data() + r1;
    const float* w2_mid = w2_vec.data() + r2;
    std::vector<float> med_grid(static_cast<size_t>(gh) * gw, 0.0f);
    const float inv_cell = 1.0f / (static_cast<float>(cell) * cell);
    const int med_threads = (static_cast<int64_t>(rh) * rw >= 32768) ? threads : 1;

    parallel_bands(static_cast<int64_t>(gh), 8, med_threads, [&](int64_t gy0, int64_t gy1) {
        std::vector<float> h1_ring(static_cast<size_t>(med_ring) * rw);
        std::vector<float> h2_ring(static_cast<size_t>(med_ring) * rw);
        std::vector<int> slot_row(static_cast<size_t>(med_ring), -1);
        std::vector<float> b1_row(static_cast<size_t>(rw));
        std::vector<float> b2_row(static_cast<size_t>(rw));

        auto ensure_med_row = [&](int row) -> int {
            const int slot = row % med_ring;
            if (slot_row[static_cast<size_t>(slot)] == row) {
                return slot;
            }
            slot_row[static_cast<size_t>(slot)] = row;
            const float* src = reduced.data() + static_cast<size_t>(row) * rw;
            blur_horiz_row(src, h1_ring.data() + static_cast<size_t>(slot) * rw, rw, w1_mid, r1);
            blur_horiz_row(src, h2_ring.data() + static_cast<size_t>(slot) * rw, rw, w2_mid, r2);
            return slot;
        };

        for (int64_t gy = gy0; gy < gy1; ++gy) {
            std::vector<float> med_acc(static_cast<size_t>(gw), 0.0f);
            std::vector<float> gray_acc(static_cast<size_t>(gw), 0.0f);
            for (int cy = 0; cy < cell; ++cy) {
                const int y = static_cast<int>(gy) * cell + cy;
                const int cs = ensure_med_row(y);
                const float* __restrict__ h1c = h1_ring.data() + static_cast<size_t>(cs) * rw;
                const float* __restrict__ h2c = h2_ring.data() + static_cast<size_t>(cs) * rw;
                const float w1c = w1_mid[0];
                const float w2c = w2_mid[0];
                for (int x = 0; x < rw; ++x) {
                    b1_row[static_cast<size_t>(x)] = h1c[x] * w1c;
                    b2_row[static_cast<size_t>(x)] = h2c[x] * w2c;
                }
                for (int k = 1; k <= r_max; ++k) {
                    const int sp = ensure_med_row(bg_reflect101(y - k, rh));
                    const int sn = ensure_med_row(bg_reflect101(y + k, rh));
                    if (k <= r1) {
                        const float wk = w1_mid[k];
                        const float* __restrict__ rp = h1_ring.data() + static_cast<size_t>(sp) * rw;
                        const float* __restrict__ rn = h1_ring.data() + static_cast<size_t>(sn) * rw;
                        for (int x = 0; x < rw; ++x) {
                            b1_row[static_cast<size_t>(x)] += (rp[x] + rn[x]) * wk;
                        }
                    }
                    if (k <= r2) {
                        const float wk = w2_mid[k];
                        const float* __restrict__ rp = h2_ring.data() + static_cast<size_t>(sp) * rw;
                        const float* __restrict__ rn = h2_ring.data() + static_cast<size_t>(sn) * rw;
                        for (int x = 0; x < rw; ++x) {
                            b2_row[static_cast<size_t>(x)] += (rp[x] + rn[x]) * wk;
                        }
                    }
                }
                const float* __restrict__ red_row = reduced.data() + static_cast<size_t>(y) * rw;
                for (int gx = 0; gx < gw; ++gx) {
                    const int x0 = gx * cell;
                    float ms = 0.0f;
                    float gs = 0.0f;
                    for (int cx = 0; cx < cell; ++cx) {
                        const float d =
                            b1_row[static_cast<size_t>(x0 + cx)] - b2_row[static_cast<size_t>(x0 + cx)];
                        ms += d * d;
                        gs += red_row[x0 + cx];
                    }
                    med_acc[static_cast<size_t>(gx)] += ms;
                    gray_acc[static_cast<size_t>(gx)] += gs;
                }
            }
            float* mg_out = med_grid.data() + static_cast<size_t>(gy) * gw;
            uint16_t* gr_out = out_gray_u16 + static_cast<size_t>(gy) * gw;
            for (int gx = 0; gx < gw; ++gx) {
                mg_out[gx] = med_acc[static_cast<size_t>(gx)] * inv_cell;
                float g = std::nearbyintf(gray_acc[static_cast<size_t>(gx)] * inv_cell);
                g = std::min(65535.0f, std::max(0.0f, g));
                gr_out[gx] = static_cast<uint16_t>(g);
            }
        }
    });

    std::vector<float> fine_blur(static_cast<size_t>(gh) * gw);
    std::vector<float> med_blur(static_cast<size_t>(gh) * gw);
    blur_sep_f32(fine_grid.data(), fine_blur.data(), gh, gw, sigma_fine, threads);
    blur_sep_f32(med_grid.data(), med_blur.data(), gh, gw, sigma_med, threads);
    for (size_t i = 0; i < fine_grid.size(); ++i) {
        out_fine_f32[i] = std::sqrt(std::max(0.0f, fine_blur[i]));
        out_med_f32[i] = std::sqrt(std::max(0.0f, med_blur[i]));
    }
    return 0;
}

int32_t of_b_bg_apply_codes_u16_cpp(
    uint16_t* codes, int32_t height, int32_t width,
    const float* weight, const float* pick,
    int32_t grid_h, int32_t grid_w,
    int32_t cov_h, int32_t cov_w,
    float step, float limit, float min_alpha,
    int32_t num_threads
) {
    if (height <= 0 || width <= 0 || grid_h <= 0 || grid_w <= 0 || cov_h <= 0 || cov_w <= 0) {
        return 0;
    }
    if (codes == nullptr || weight == nullptr || pick == nullptr) {
        return 0;
    }
    const double sx = static_cast<double>(grid_w) / cov_w;
    const double sy = static_cast<double>(grid_h) / cov_h;
    std::vector<int32_t> lx(static_cast<size_t>(width));
    std::vector<int32_t> rx(static_cast<size_t>(width));
    std::vector<float> fx(static_cast<size_t>(width));
    for (int x = 0; x < width; ++x) {
        double pos = (static_cast<double>(x) + 0.5) * sx - 0.5;
        pos = std::min(static_cast<double>(grid_w - 1), std::max(0.0, pos));
        const int32_t first = std::min(grid_w - 1, static_cast<int32_t>(pos));
        lx[static_cast<size_t>(x)] = first;
        rx[static_cast<size_t>(x)] = std::min(grid_w - 1, first + 1);
        fx[static_cast<size_t>(x)] = static_cast<float>(pos - first);
    }
    int threads = 1;
    if (static_cast<int64_t>(height) * width >= 65536) {
        threads = num_threads > 0
            ? num_threads
            : static_cast<int>(std::thread::hardware_concurrency());
        threads = std::max(1, threads);
    }
    const float hi = std::max(0.0f, std::min(limit, 65535.0f));
    parallel_bands(static_cast<int64_t>(height), 64, threads, [&](int64_t start, int64_t stop) {
        for (int64_t yy = start; yy < stop; ++yy) {
            const int32_t y = static_cast<int32_t>(yy);
            double pos = (static_cast<double>(y) + 0.5) * sy - 0.5;
            pos = std::min(static_cast<double>(grid_h - 1), std::max(0.0, pos));
            const int32_t ay = std::min(grid_h - 1, static_cast<int32_t>(pos));
            const int32_t by = std::min(grid_h - 1, ay + 1);
            const float fy = static_cast<float>(pos - ay);
            const int32_t row_a = ay * grid_w;
            const int32_t row_b = by * grid_w;
            uint16_t* out_row = codes + static_cast<size_t>(y) * width;
            for (int x = 0; x < width; ++x) {
                const int32_t xl = lx[static_cast<size_t>(x)];
                const int32_t xr = rx[static_cast<size_t>(x)];
                const float xf = fx[static_cast<size_t>(x)];
                const float wa0 = weight[row_a + xl];
                const float wa1 = weight[row_a + xr];
                const float wb0 = weight[row_b + xl];
                const float wb1 = weight[row_b + xr];
                const float alpha_a = wa0 + xf * (wa1 - wa0);
                const float alpha_b = wb0 + xf * (wb1 - wb0);
                const float alpha = alpha_a + fy * (alpha_b - alpha_a);
                if (alpha < min_alpha) {
                    continue;
                }
                const float pa0 = pick[row_a + xl] * step;
                const float pa1 = pick[row_a + xr] * step;
                const float pb0 = pick[row_b + xl] * step;
                const float pb1 = pick[row_b + xr] * step;
                const float wanted_a = pa0 + xf * (pa1 - pa0);
                const float wanted_b = pb0 + xf * (pb1 - pb0);
                const float wanted = wanted_a + fy * (wanted_b - wanted_a);
                const float c = static_cast<float>(out_row[x]);
                float v = std::nearbyintf(c + alpha * (wanted - c));
                v = std::min(hi, std::max(0.0f, v));
                out_row[x] = static_cast<uint16_t>(v);
            }
        }
    });
    return 0;
}

void of_b_bg_close_dips_f32_cpp(
    const float* depth, int32_t height, int32_t width,
    int32_t count, int32_t area, float* out
) {
    const int64_t n64 = static_cast<int64_t>(height) * width;
    if (height <= 0 || width <= 0 || depth == nullptr || out == nullptr) {
        return;
    }
    const int32_t n = static_cast<int32_t>(n64);
    std::memcpy(out, depth, static_cast<size_t>(n) * sizeof(float));
    float min_val = depth[0];
    for (int32_t i = 1; i < n; ++i) {
        if (depth[i] < min_val) {
            min_val = depth[i];
        }
    }
    const int32_t first = static_cast<int32_t>(std::floor(min_val));
    if (first >= count) {
        return;
    }
    const int32_t num_levels = count - first;
    std::vector<int32_t> bucket_count(static_cast<size_t>(num_levels), 0);
    for (int32_t i = 0; i < n; ++i) {
        int32_t b = static_cast<int32_t>(std::ceil(depth[i])) - first;
        if (b < 0) {
            b = 0;
        }
        if (b < num_levels) {
            ++bucket_count[static_cast<size_t>(b)];
        }
    }
    std::vector<int32_t> bucket_off(static_cast<size_t>(num_levels) + 1, 0);
    for (int32_t l = 0; l < num_levels; ++l) {
        bucket_off[static_cast<size_t>(l + 1)] = bucket_off[static_cast<size_t>(l)] + bucket_count[static_cast<size_t>(l)];
    }
    std::vector<int32_t> order(static_cast<size_t>(bucket_off[static_cast<size_t>(num_levels)]));
    std::vector<int32_t> cursor(bucket_off.begin(), bucket_off.begin() + num_levels);
    for (int32_t i = 0; i < n; ++i) {
        int32_t b = static_cast<int32_t>(std::ceil(depth[i])) - first;
        if (b < 0) {
            b = 0;
        }
        if (b < num_levels) {
            order[static_cast<size_t>(cursor[static_cast<size_t>(b)]++)] = i;
        }
    }

    std::vector<int32_t> parent(static_cast<size_t>(n), -1);
    std::vector<int32_t> comp_size(static_cast<size_t>(n), 1);
    std::vector<int32_t> head(static_cast<size_t>(n), -1);
    std::vector<int32_t> tail(static_cast<size_t>(n), -1);
    std::vector<int32_t> next_w(static_cast<size_t>(n), -1);

    auto find_root = [&](int32_t x) -> int32_t {
        int32_t r = x;
        while (parent[static_cast<size_t>(r)] != r) {
            r = parent[static_cast<size_t>(r)];
        }
        while (parent[static_cast<size_t>(x)] != r) {
            const int32_t p = parent[static_cast<size_t>(x)];
            parent[static_cast<size_t>(x)] = r;
            x = p;
        }
        return r;
    };

    auto drain_root = [&](int32_t r, float floor_lvl) {
        int32_t c = head[static_cast<size_t>(r)];
        while (c != -1) {
            const int32_t nxt = next_w[static_cast<size_t>(c)];
            next_w[static_cast<size_t>(c)] = -1;
            if (floor_lvl > out[static_cast<size_t>(c)]) {
                out[static_cast<size_t>(c)] = floor_lvl;
            }
            c = nxt;
        }
        head[static_cast<size_t>(r)] = -1;
        tail[static_cast<size_t>(r)] = -1;
    };

    constexpr int32_t dy8[8] = {-1, -1, -1, 0, 0, 1, 1, 1};
    constexpr int32_t dx8[8] = {-1, 0, 1, -1, 1, -1, 0, 1};

    for (int32_t l = 0; l < num_levels; ++l) {
        const int32_t start = bucket_off[static_cast<size_t>(l)];
        const int32_t end = bucket_off[static_cast<size_t>(l + 1)];
        if (start == end) {
            continue;
        }
        const float floor_lvl = static_cast<float>(first + l - 1);
        for (int32_t idx = start; idx < end; ++idx) {
            const int32_t u = order[static_cast<size_t>(idx)];
            parent[static_cast<size_t>(u)] = u;
            comp_size[static_cast<size_t>(u)] = 1;
            head[static_cast<size_t>(u)] = u;
            tail[static_cast<size_t>(u)] = u;
            next_w[static_cast<size_t>(u)] = -1;

            int32_t ru = u;
            const int32_t uy = u / width;
            const int32_t ux = u - uy * width;
            for (int d = 0; d < 8; ++d) {
                const int32_t ny = uy + dy8[d];
                const int32_t nx = ux + dx8[d];
                if (ny < 0 || ny >= height || nx < 0 || nx >= width) {
                    continue;
                }
                const int32_t v = ny * width + nx;
                if (parent[static_cast<size_t>(v)] == -1) {
                    continue;
                }
                int32_t rv = find_root(v);
                if (ru == rv) {
                    continue;
                }
                if (comp_size[static_cast<size_t>(ru)] < comp_size[static_cast<size_t>(rv)]) {
                    std::swap(ru, rv);
                }
                parent[static_cast<size_t>(rv)] = ru;
                comp_size[static_cast<size_t>(ru)] += comp_size[static_cast<size_t>(rv)];
                const int32_t h_rv = head[static_cast<size_t>(rv)];
                if (h_rv != -1) {
                    if (head[static_cast<size_t>(ru)] == -1) {
                        head[static_cast<size_t>(ru)] = h_rv;
                        tail[static_cast<size_t>(ru)] = tail[static_cast<size_t>(rv)];
                    } else {
                        next_w[static_cast<size_t>(tail[static_cast<size_t>(ru)])] = h_rv;
                        tail[static_cast<size_t>(ru)] = tail[static_cast<size_t>(rv)];
                    }
                    head[static_cast<size_t>(rv)] = -1;
                    tail[static_cast<size_t>(rv)] = -1;
                }
            }
            if (comp_size[static_cast<size_t>(ru)] >= area && head[static_cast<size_t>(ru)] != -1) {
                drain_root(ru, floor_lvl);
            }
        }
    }
}

void of_b_bg_median_sq_f16_cpp(
    const uint16_t* stack_f16_bits, int32_t count, int32_t rows, int32_t cols,
    float* out_f32, int32_t num_threads
) {
    if (count <= 0 || rows <= 0 || cols <= 0 || stack_f16_bits == nullptr || out_f32 == nullptr) {
        return;
    }
    const auto& lut = f16_lut();
    const int32_t middle = (count - 1) / 2;
    const size_t plane = static_cast<size_t>(rows) * cols;
    int threads = 1;
    if (static_cast<int64_t>(count) * rows * cols >= 65536) {
        threads = num_threads > 0
            ? num_threads
            : static_cast<int>(std::thread::hardware_concurrency());
        threads = std::max(1, threads);
    }
    parallel_bands(static_cast<int64_t>(rows), 8, threads, [&](int64_t y0, int64_t y1) {
        std::vector<float> buf(static_cast<size_t>(count));
        for (int64_t y = y0; y < y1; ++y) {
            const size_t row_off = static_cast<size_t>(y) * cols;
            float* out_row = out_f32 + row_off;
            for (int32_t x = 0; x < cols; ++x) {
                const size_t cell = row_off + static_cast<size_t>(x);
                for (int32_t i = 0; i < count; ++i) {
                    buf[static_cast<size_t>(i)] = lut[stack_f16_bits[static_cast<size_t>(i) * plane + cell]];
                }
                std::nth_element(buf.begin(), buf.begin() + middle, buf.end());
                const float v = buf[static_cast<size_t>(middle)];
                out_row[x] = v * v;
            }
        }
    });
}

}  // namespace openfocus
