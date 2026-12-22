#include "native_openfocus_align.hpp"

#include "alignment_kernels.hpp"
#include "native_exposure.hpp"
#include "openfocus_ab.hpp"
#include "thread_pool.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <vector>

namespace openfocus {
namespace native_align {
namespace {

constexpr double kPi = 3.14159265358979323846;
constexpr float kPiF32 = 3.14159265358979323846f;
constexpr float kBigF32 = 1.0e6f;
constexpr int64_t kMaxWorkDim = 1280;

constexpr int64_t kRefineLevelCap = 1024;
constexpr int64_t kRefineMinLevel = 32;
constexpr int64_t kRefineTopMinSide = 192;
constexpr int kRefineGridX = 80;
constexpr int kRefineGridY = 64;
constexpr int64_t kRefineRim = 4;
constexpr int64_t kRefineRimLongSide = 768;
constexpr int kRefineMaxSteps = 6;
constexpr int kRefineMinSamples = 50;
constexpr double kRefineStepCorrFloor = 0.5;
constexpr double kRefineEvalCorrGate = 0.65;
constexpr double kRefineSupportGate = 0.5;
constexpr double kRefineCondLimit = 1.0e5;
constexpr double kRefineTextureShare = 1.0e-3;
constexpr double kRefineChangeMin = 0.004;
constexpr double kRefineChangeMax = 3.0;

using F8 = std::array<float, 8>;

constexpr F8 kIdentityF8 = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 1.0f, 1.0f, 1.0f};

struct UvFields {
    float p08 = 0.0f;
    float p0c = 0.0f;
    float p18 = 1.0f;
    float p1c = 1.0f;
    float tx = 0.0f;
    float ty = 0.0f;
    float cx = 0.0f;
    float cy = 0.0f;
};

struct U16Plane {
    int64_t height = 0;
    int64_t width = 0;
    std::vector<uint16_t> data;

    bool empty() const noexcept { return height <= 0 || width <= 0 || data.empty(); }

    ArrayView view() const noexcept {
        ArrayView v{};
        v.data = const_cast<uint16_t*>(data.data());
        v.shape[0] = height;
        v.shape[1] = width;
        v.stride[0] = width;
        v.stride[1] = 1;
        v.ndim = 2;
        v.itemsize = 2;
        v.is_signed = false;
        v.is_float = false;
        return v;
    }
};

struct U16Pyramid {
    std::vector<U16Plane> levels;
    bool empty() const noexcept { return levels.empty(); }
};

void set_identity_mat3(double M[9]) noexcept {
    M[0] = 1.0; M[1] = 0.0; M[2] = 0.0;
    M[3] = 0.0; M[4] = 1.0; M[5] = 0.0;
    M[6] = 0.0; M[7] = 0.0; M[8] = 1.0;
}

inline float safe_div_f32(float num, float denom) noexcept {
    return (denom != 0.0f) ? (num / denom) : kBigF32;
}

inline void rot_trig_f32(float rot_deg, float& out_s, float& out_c) noexcept {
    const float rad = (-rot_deg) * kPiF32 / 180.0f;
    out_s = std::sin(rad);
    out_c = std::cos(rad);
}

UvFields gpu_params_f8(const F8& f8) noexcept {
    float s = 0.0f;
    float c = 1.0f;
    rot_trig_f32(f8[4], s, c);
    UvFields f{};
    f.p08 = safe_div_f32(s, f8[5]);
    f.p0c = safe_div_f32(s, f8[6]);
    f.p18 = safe_div_f32(c, f8[5]);
    f.p1c = safe_div_f32(c, f8[6]);
    f.tx = f8[0];
    f.ty = f8[1];
    f.cx = f8[2];
    f.cy = f8[3];
    return f;
}

inline void map_point_f32(const UvFields& f, float x, float y, float& u, float& v) noexcept {
    const float dx = x - f.cx;
    const float dy = y - f.cy;
    v = (dy * f.p1c - dx * f.p08) + f.ty;
    u = (dx * f.p18 + dy * f.p0c) + f.tx;
}

bool is_identity_f8(const F8& f8) noexcept {
    return f8[0] == f8[2] && f8[1] == f8[3] && f8[4] == 0.0f && f8[5] == 1.0f && f8[6] == 1.0f;
}

void f8_to_inverse_matrix(const F8& f8, double out_minv[9]) noexcept {
    const UvFields f = gpu_params_f8(f8);
    const double a = static_cast<double>(f.p18);
    const double b = static_cast<double>(f.p0c);
    const double c = static_cast<double>(f.p08);
    const double d = static_cast<double>(f.p1c);
    const double tx = static_cast<double>(f8[0]);
    const double ty = static_cast<double>(f8[1]);
    const double cx = static_cast<double>(f8[2]);
    const double cy = static_cast<double>(f8[3]);
    out_minv[0] = a;
    out_minv[1] = b;
    out_minv[2] = tx - a * cx - b * cy;
    out_minv[3] = -c;
    out_minv[4] = d;
    out_minv[5] = ty + c * cx - d * cy;
    out_minv[6] = 0.0;
    out_minv[7] = 0.0;
    out_minv[8] = 1.0;
}

F8 scale_f8_to_full(const F8& work_f8, double work_scale) noexcept {
    if (work_scale == 1.0) {
        return work_f8;
    }
    const double offset = (work_scale - 1.0) * 0.5;
    F8 out = work_f8;
    out[0] = static_cast<float>(static_cast<double>(work_f8[0]) * work_scale + offset);
    out[1] = static_cast<float>(static_cast<double>(work_f8[1]) * work_scale + offset);
    out[2] = static_cast<float>(static_cast<double>(work_f8[2]) * work_scale + offset);
    out[3] = static_cast<float>(static_cast<double>(work_f8[3]) * work_scale + offset);
    return out;
}

bool check_motion_bounds(const double M[9], int64_t height, int64_t width) noexcept {
    for (int k = 0; k < 9; ++k) {
        if (!std::isfinite(M[k])) {
            return false;
        }
    }
    const double det_ul = M[0] * M[4] - M[1] * M[3];
    if (!(det_ul > 0.5 && det_ul < 2.0)) {
        return false;
    }
    const double sx = std::hypot(M[0], M[3]);
    const double sy = std::hypot(M[1], M[4]);
    if (sx < 0.75 || sx > 1.33 || sy < 0.75 || sy > 1.33) {
        return false;
    }
    const double rot_deg = std::abs(std::atan2(M[3], M[0])) * (180.0 / kPi);
    if (rot_deg > 25.0) {
        return false;
    }
    const double cx = static_cast<double>(width - 1) * 0.5;
    const double cy = static_cast<double>(height - 1) * 0.5;
    const double mx = M[0] * cx + M[1] * cy + M[2];
    const double my = M[3] * cx + M[4] * cy + M[5];
    if (std::abs(mx - cx) > 0.35 * static_cast<double>(width)
            || std::abs(my - cy) > 0.35 * static_cast<double>(height)) {
        return false;
    }
    return true;
}

U16Plane fast_downsize_plane(const U16Plane& src, int n_threads) {
    U16Plane dst{};
    dst.height = (src.height + 1) / 2;
    dst.width = (src.width + 1) / 2;
    dst.data.resize(static_cast<size_t>(dst.height) * static_cast<size_t>(dst.width));
    const ArrayView sv = src.view();
    const ArrayView dv = dst.view();
    const int threads = (src.height * src.width >= 262144) ? std::max(1, n_threads) : 1;
    if (threads > 1 && dst.height >= 64) {
        openfocus::parallel_bands(dst.height, 64, threads, [&](int64_t y0, int64_t y1) {
            openfocus::of_align_fast_downsize_u16_rows_cpp(sv, dv, y0, y1);
        });
    } else {
        openfocus::of_align_fast_downsize_u16_rows_cpp(sv, dv, 0, dst.height);
    }
    return dst;
}

U16Pyramid build_u16_pyramid(const U16Plane& base, int min_dim, int n_threads) {
    U16Pyramid pyr;
    pyr.levels.reserve(8u);
    pyr.levels.push_back(base);
    while (std::min(pyr.levels.back().height, pyr.levels.back().width) >= static_cast<int64_t>(min_dim)) {
        U16Plane next = fast_downsize_plane(pyr.levels.back(), n_threads);
        if (std::min(next.height, next.width) < 2) {
            break;
        }
        pyr.levels.push_back(std::move(next));
    }
    while (pyr.levels.size() > 1u
            && std::min(pyr.levels.back().height, pyr.levels.back().width) < static_cast<int64_t>(min_dim)) {
        pyr.levels.pop_back();
    }
    return pyr;
}

void rgb_to_work_gray16(
    const uint8_t* raw,
    int itemsize,
    int64_t full_h,
    int64_t full_w,
    int downsize_steps,
    int n_threads,
    U16Plane& out_gray,
    bool& out_uniform,
    double& out_mean
) {
    ArrayView rgb_view{};
    rgb_view.data = const_cast<uint8_t*>(raw);
    rgb_view.shape[0] = full_h;
    rgb_view.shape[1] = full_w;
    rgb_view.shape[2] = 3;
    rgb_view.stride[0] = full_w * 3;
    rgb_view.stride[1] = 3;
    rgb_view.stride[2] = 1;
    rgb_view.ndim = 3;
    rgb_view.itemsize = itemsize;
    rgb_view.is_signed = false;
    rgb_view.is_float = false;

    U16Plane full_gray{};
    full_gray.height = full_h;
    full_gray.width = full_w;
    full_gray.data.resize(static_cast<size_t>(full_h) * static_cast<size_t>(full_w));
    const ArrayView gv = full_gray.view();
    const int threads = (full_h * full_w >= 262144) ? std::max(1, n_threads) : 1;
    if (threads > 1 && full_h >= 64) {
        openfocus::parallel_bands(full_h, 128, threads, [&](int64_t y0, int64_t y1) {
            openfocus::of_align_gray16_rows_cpp(rgb_view, gv, y0, y1);
        });
    } else {
        openfocus::of_align_gray16_rows_cpp(rgb_view, gv, 0, full_h);
    }

    U16Plane curr = std::move(full_gray);
    for (int step = 0; step < downsize_steps; ++step) {
        curr = fast_downsize_plane(curr, n_threads);
    }

    uint16_t lo = std::numeric_limits<uint16_t>::max();
    uint16_t hi = 0u;
    uint64_t sum = 0u;
    for (uint16_t v : curr.data) {
        if (v < lo) {
            lo = v;
        }
        if (v > hi) {
            hi = v;
        }
        sum += v;
    }
    out_uniform = (std::min(curr.height, curr.width) >= 2 && lo == hi);
    out_mean = curr.data.empty() ? 0.0 : (static_cast<double>(sum) / static_cast<double>(curr.data.size()));
    out_gray = std::move(curr);
}

void normalize_gray16_mean_inplace(U16Plane& plane, double curr_mean, double ref_mean) noexcept {
    if (plane.data.empty() || ref_mean <= 256.0 || curr_mean <= 256.0) {
        return;
    }
    const double ratio = ref_mean / curr_mean;
    if (!std::isfinite(ratio) || ratio < 0.25 || ratio > 4.0 || std::abs(ratio - 1.0) < 0.02) {
        return;
    }
    const float gain = static_cast<float>(ratio);
    for (uint16_t& px : plane.data) {
        const float scaled = std::nearbyintf(static_cast<float>(px) * gain);
        px = static_cast<uint16_t>(std::clamp(scaled, 0.0f, 65535.0f));
    }
}

bool planes_equal(const U16Plane& a, const U16Plane& b) noexcept {
    if (a.height != b.height || a.width != b.width || a.data.size() != b.data.size()) {
        return false;
    }
    if (a.data.empty()) {
        return true;
    }
    return std::memcmp(a.data.data(), b.data.data(), a.data.size() * sizeof(uint16_t)) == 0;
}

struct InscribedBox {
    bool valid = false;
    int64_t x_lo = 0;
    int64_t x_hi = 0;
    int64_t y_lo = 0;
    int64_t y_hi = 0;
};

InscribedBox valid_inscribed_box(const F8& f8, int64_t w, int64_t h, int64_t pad = 2) noexcept {
    InscribedBox box{};
    if (is_identity_f8(f8)) {
        return box;
    }
    double m[9];
    f8_to_inverse_matrix(f8, m);
    const double det = m[0] * m[4] - m[1] * m[3];
    if (!std::isfinite(det) || std::abs(det) < 1e-12) {
        return box;
    }
    const double inv_det = 1.0 / det;
    const double f00 = m[4] * inv_det;
    const double f01 = -m[1] * inv_det;
    const double f10 = -m[3] * inv_det;
    const double f11 = m[0] * inv_det;
    const double f02 = -(f00 * m[2] + f01 * m[5]);
    const double f12 = -(f10 * m[2] + f11 * m[5]);

    const double corners[4][2] = {
        {0.0, 0.0},
        {static_cast<double>(w - 1), 0.0},
        {0.0, static_cast<double>(h - 1)},
        {static_cast<double>(w - 1), static_cast<double>(h - 1)},
    };
    double mx[4];
    double my[4];
    for (int i = 0; i < 4; ++i) {
        mx[i] = f00 * corners[i][0] + f01 * corners[i][1] + f02;
        my[i] = f10 * corners[i][0] + f11 * corners[i][1] + f12;
        if (!std::isfinite(mx[i]) || !std::isfinite(my[i])) {
            return box;
        }
    }

    const int64_t x_lo = std::max<int64_t>(
        0, static_cast<int64_t>(std::ceil(std::max(mx[0], mx[2]))) + pad);
    const int64_t x_hi = std::min<int64_t>(
        w, static_cast<int64_t>(std::floor(std::min(mx[1], mx[3]))) - pad + 1);
    const int64_t y_lo = std::max<int64_t>(
        0, static_cast<int64_t>(std::ceil(std::max(my[0], my[1]))) + pad);
    const int64_t y_hi = std::min<int64_t>(
        h, static_cast<int64_t>(std::floor(std::min(my[2], my[3]))) - pad + 1);
    if (x_hi - x_lo < 8 || y_hi - y_lo < 8) {
        return box;
    }
    box.valid = true;
    box.x_lo = x_lo;
    box.x_hi = x_hi;
    box.y_lo = y_lo;
    box.y_hi = y_hi;
    return box;
}

inline float div_rot_f32(float coef_eff, float half_dim) noexcept {
    const double inv_half = 1.0 / std::max(1.0, static_cast<double>(half_dim));
    return static_cast<float>(
        std::asin(std::min(1.0, inv_half)) * static_cast<double>(coef_eff) * (180.0 / kPi));
}

inline void cnt_step_f32(float rng, float div, int grid_half, int64_t& out_cnt, float& out_step) noexcept {
    if (rng <= 0.0f || div <= 0.0f) {
        out_cnt = 1;
        out_step = 0.0f;
        return;
    }
    const int32_t n32 = static_cast<int32_t>(std::trunc(rng / div));
    const int32_t a = (n32 * 2) | 1;
    const int32_t cap = (2 * grid_half) | 1;
    const int32_t cnt = (a < cap ? a : cap) | 1;
    out_cnt = static_cast<int64_t>(std::max<int32_t>(1, cnt));
    out_step = (out_cnt > 1) ? (2.0f * rng / static_cast<float>(out_cnt - 1)) : 0.0f;
}

inline float centered_coord_f32(
    int64_t count,
    int64_t t,
    float step,
    float base_val,
    bool scale_by_m,
    float M
) noexcept {
    float d = (static_cast<float>(1 - count) * 0.5f + static_cast<float>(t)) * step;
    if (scale_by_m) {
        d = d * M;
        d = d + d;
    }
    return d + base_val;
}

bool grid_level_4d_cpp(
    const U16Plane& img_a,
    const U16Plane& img_b,
    const F8& base_in,
    const std::array<float, 4>& ranges_in,
    float coef_eff,
    int grid_half,
    int divisor,
    int max_rounds,
    int n_threads,
    const F8* init_f8,
    const std::function<bool()>& is_cancelled,
    F8& out_f8,
    bool& out_cancelled
) {
    out_cancelled = false;
    const int64_t H = img_a.height;
    const int64_t W = img_a.width;
    const float half_dim = static_cast<float>(std::max<int64_t>(1, std::max(W, H) / 2));
    const float M = half_dim;
    const float div_shift = static_cast<float>(static_cast<double>(coef_eff) * 0.5 / static_cast<double>(M));
    const float div_mag = static_cast<float>(static_cast<double>(coef_eff) / static_cast<double>(M));
    const float div_rot = div_rot_f32(coef_eff, half_dim);
    const std::array<float, 4> divs = {div_shift, div_shift, div_mag, div_rot};

    const double area = static_cast<double>(W) * static_cast<double>(H);
    const double div_d = static_cast<double>(std::max(1, divisor));
    const int64_t x_step = std::max<int64_t>(1, static_cast<int64_t>(std::sqrt(area / div_d)));
    const int64_t row_step = std::max<int64_t>(1, static_cast<int64_t>(area / div_d / static_cast<double>(x_step)));
    int64_t x_start = std::min(W / 2, x_step / 2);
    int64_t y_start = std::min(H / 2, row_step / 2);
    int64_t x_stop = W;
    int64_t y_stop = H;

    if (init_f8 != nullptr) {
        const InscribedBox box = valid_inscribed_box(*init_f8, W, H);
        if (box.valid) {
            const int64_t bx0 = std::max(x_start, box.x_lo);
            const int64_t by0 = std::max(y_start, box.y_lo);
            const int64_t bx1 = std::min(W, box.x_hi);
            const int64_t by1 = std::min(H, box.y_hi);
            if (bx0 < bx1 && by0 < by1) {
                x_start = bx0;
                y_start = by0;
                x_stop = bx1;
                y_stop = by1;
            }
        }
    }

    std::vector<int64_t> xs_i;
    std::vector<int64_t> ys_i;
    for (int64_t x = x_start; x < x_stop; x += x_step) {
        xs_i.push_back(x);
    }
    for (int64_t y = y_start; y < y_stop; y += row_step) {
        ys_i.push_back(y);
    }
    if (xs_i.empty() || ys_i.empty()) {
        return false;
    }

    const int64_t nxx = static_cast<int64_t>(xs_i.size());
    const int64_t nyy = static_cast<int64_t>(ys_i.size());
    std::vector<float> xs_f(static_cast<size_t>(nxx));
    std::vector<float> ys_f(static_cast<size_t>(nyy));
    for (int64_t i = 0; i < nxx; ++i) {
        xs_f[static_cast<size_t>(i)] = static_cast<float>(xs_i[static_cast<size_t>(i)]);
    }
    for (int64_t i = 0; i < nyy; ++i) {
        ys_f[static_cast<size_t>(i)] = static_cast<float>(ys_i[static_cast<size_t>(i)]);
    }

    U16Plane ref_grid{};
    ref_grid.height = nyy;
    ref_grid.width = nxx;
    ref_grid.data.resize(static_cast<size_t>(nyy) * static_cast<size_t>(nxx));
    for (int64_t iy = 0; iy < nyy; ++iy) {
        const uint16_t* srow = img_a.data.data() + static_cast<size_t>(ys_i[static_cast<size_t>(iy)] * W);
        uint16_t* drow = ref_grid.data.data() + static_cast<size_t>(iy * nxx);
        for (int64_t ix = 0; ix < nxx; ++ix) {
            drow[ix] = srow[xs_i[static_cast<size_t>(ix)]];
        }
    }

    const ArrayView ref_view = ref_grid.view();
    const ArrayView b_view = img_b.view();
    const int64_t samples = nxx * nyy;

    F8 base = base_in;
    std::array<float, 4> rng = ranges_in;
    F8 f8 = base;

    for (int rnd = 0; rnd < max_rounds; ++rnd) {
        if (is_cancelled && is_cancelled()) {
            out_cancelled = true;
            return false;
        }
        int64_t cnts[4] = {1, 1, 1, 1};
        float steps[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (int k = 0; k < 4; ++k) {
            cnt_step_f32(rng[static_cast<size_t>(k)], divs[static_cast<size_t>(k)],
                         grid_half, cnts[k], steps[k]);
        }
        const int64_t N = cnts[0] * cnts[1] * cnts[2] * cnts[3];
        if (N <= 1) {
            f8 = base;
            break;
        }
        if (N > 20000000) {
            return false;
        }

        std::vector<float> cx_tab(static_cast<size_t>(cnts[0]));
        std::vector<float> cy_tab(static_cast<size_t>(cnts[1]));
        std::vector<float> mag_tab(static_cast<size_t>(cnts[2]));
        std::vector<float> rot_tab(static_cast<size_t>(cnts[3]));
        for (int64_t i = 0; i < cnts[0]; ++i) {
            cx_tab[static_cast<size_t>(i)] = centered_coord_f32(cnts[0], i, steps[0], base[2], true, M);
        }
        for (int64_t i = 0; i < cnts[1]; ++i) {
            cy_tab[static_cast<size_t>(i)] = centered_coord_f32(cnts[1], i, steps[1], base[3], true, M);
        }
        for (int64_t i = 0; i < cnts[2]; ++i) {
            mag_tab[static_cast<size_t>(i)] = centered_coord_f32(cnts[2], i, steps[2], base[5], false, M);
        }
        for (int64_t i = 0; i < cnts[3]; ++i) {
            rot_tab[static_cast<size_t>(i)] = centered_coord_f32(cnts[3], i, steps[3], base[4], false, M);
        }

        std::vector<float> p08_data(static_cast<size_t>(cnts[3] * cnts[2]));
        std::vector<float> p18_data(static_cast<size_t>(cnts[3] * cnts[2]));
        for (int64_t ir = 0; ir < cnts[3]; ++ir) {
            float s = 0.0f;
            float c = 1.0f;
            rot_trig_f32(rot_tab[static_cast<size_t>(ir)], s, c);
            for (int64_t im = 0; im < cnts[2]; ++im) {
                const float mag = mag_tab[static_cast<size_t>(im)];
                p08_data[static_cast<size_t>(ir * cnts[2] + im)] = safe_div_f32(s, mag);
                p18_data[static_cast<size_t>(ir * cnts[2] + im)] = safe_div_f32(c, mag);
            }
        }

        ArrayView p08_view{};
        p08_view.data = p08_data.data();
        p08_view.shape[0] = cnts[3];
        p08_view.shape[1] = cnts[2];
        p08_view.stride[0] = cnts[2];
        p08_view.stride[1] = 1;
        p08_view.ndim = 2;
        p08_view.itemsize = 4;
        p08_view.is_signed = true;
        p08_view.is_float = true;

        ArrayView p18_view = p08_view;
        p18_view.data = p18_data.data();

        const int64_t wave = is_cancelled
            ? std::max<int64_t>(256, 2097152 / std::max<int64_t>(1, samples))
            : N;
        int64_t best_k = -1;
        float best_sc = std::numeric_limits<float>::infinity();
        const int workers = (N * samples >= 16384) ? std::max(1, n_threads) : 1;

        for (int64_t k0 = 0; k0 < N; k0 += wave) {
            if (is_cancelled && is_cancelled()) {
                out_cancelled = true;
                return false;
            }
            const int64_t k1 = std::min(N, k0 + wave);
            const auto [wk, wsc] = openfocus::of_align_score_grid_4d_parallel_cpp(
                ref_view, b_view,
                xs_f.data(), nxx, ys_f.data(), nyy,
                base[0], base[1],
                cx_tab.data(), cy_tab.data(),
                p08_view, p18_view,
                cnts[0], cnts[1], cnts[2], cnts[3],
                k0, k1, workers);
            if (wk >= 0 && (wsc < best_sc || (wsc == best_sc && (best_k < 0 || wk < best_k)))) {
                best_sc = wsc;
                best_k = wk;
            }
        }

        if (best_k < 0) {
            return false;
        }
        int64_t rem = best_k;
        const int64_t ix = rem % cnts[0];
        rem /= cnts[0];
        const int64_t iy = rem % cnts[1];
        rem /= cnts[1];
        const int64_t im = rem % cnts[2];
        const int64_t ir = rem / cnts[2];

        f8 = {
            base[0], base[1],
            cx_tab[static_cast<size_t>(ix)],
            cy_tab[static_cast<size_t>(iy)],
            rot_tab[static_cast<size_t>(ir)],
            mag_tab[static_cast<size_t>(im)],
            mag_tab[static_cast<size_t>(im)],
            1.0f,
        };
        base = f8;
        for (int k = 0; k < 4; ++k) {
            if (cnts[k] > 1) {
                rng[static_cast<size_t>(k)] = std::min(steps[k], rng[static_cast<size_t>(k)] * 0.5f);
            }
        }
    }

    out_f8 = f8;
    return true;
}

// Computes condition number (lambda_max / lambda_min) of a small symmetric
// matrix (1 <= p <= 4) using Jacobi rotations.
double sym_cond_number(const double A_in[16], int p) noexcept {
    if (p <= 0 || p > 4) {
        return std::numeric_limits<double>::infinity();
    }
    if (p == 1) {
        return (A_in[0] > 0.0 && std::isfinite(A_in[0])) ? 1.0 : std::numeric_limits<double>::infinity();
    }
    double A[4][4]{};
    for (int r = 0; r < p; ++r) {
        for (int c = 0; c < p; ++c) {
            A[r][c] = A_in[r * p + c];
            if (!std::isfinite(A[r][c])) {
                return std::numeric_limits<double>::infinity();
            }
        }
    }
    for (int sweep = 0; sweep < 24; ++sweep) {
        double max_off = 0.0;
        int ip = 0;
        int iq = 1;
        for (int r = 0; r < p; ++r) {
            for (int c = r + 1; c < p; ++c) {
                const double v = std::abs(A[r][c]);
                if (v > max_off) {
                    max_off = v;
                    ip = r;
                    iq = c;
                }
            }
        }
        if (max_off <= 1e-15) {
            break;
        }
        const double app = A[ip][ip];
        const double aqq = A[iq][iq];
        const double apq = A[ip][iq];
        const double tau = (aqq - app) / (2.0 * apq);
        const double t = (tau >= 0.0)
            ? (1.0 / (tau + std::sqrt(1.0 + tau * tau)))
            : (-1.0 / (-tau + std::sqrt(1.0 + tau * tau)));
        const double c = 1.0 / std::sqrt(1.0 + t * t);
        const double s = t * c;
        A[ip][ip] = app - t * apq;
        A[iq][iq] = aqq + t * apq;
        A[ip][iq] = 0.0;
        A[iq][ip] = 0.0;
        for (int k = 0; k < p; ++k) {
            if (k == ip || k == iq) {
                continue;
            }
            const double akp = A[k][ip];
            const double akq = A[k][iq];
            A[k][ip] = c * akp - s * akq;
            A[ip][k] = A[k][ip];
            A[k][iq] = s * akp + c * akq;
            A[iq][k] = A[k][iq];
        }
    }
    double lo = std::numeric_limits<double>::infinity();
    double hi = 0.0;
    for (int i = 0; i < p; ++i) {
        const double ev = A[i][i];
        if (!std::isfinite(ev) || ev <= 0.0) {
            return std::numeric_limits<double>::infinity();
        }
        lo = std::min(lo, ev);
        hi = std::max(hi, ev);
    }
    return (lo > 0.0) ? (hi / lo) : std::numeric_limits<double>::infinity();
}

bool solve_small_linear(const double A_in[16], const double b_in[4], int p, double x_out[4]) noexcept {
    double aug[4][5]{};
    for (int r = 0; r < p; ++r) {
        for (int c = 0; c < p; ++c) {
            aug[r][c] = A_in[r * p + c];
        }
        aug[r][p] = b_in[r];
    }
    for (int col = 0; col < p; ++col) {
        int piv = col;
        double best = std::abs(aug[col][col]);
        for (int r = col + 1; r < p; ++r) {
            const double v = std::abs(aug[r][col]);
            if (v > best) {
                best = v;
                piv = r;
            }
        }
        if (!(best > 1e-18) || !std::isfinite(best)) {
            return false;
        }
        if (piv != col) {
            for (int c = col; c <= p; ++c) {
                std::swap(aug[col][c], aug[piv][c]);
            }
        }
        const double diag = aug[col][col];
        for (int r = col + 1; r < p; ++r) {
            const double factor = aug[r][col] / diag;
            aug[r][col] = 0.0;
            for (int c = col + 1; c <= p; ++c) {
                aug[r][c] -= factor * aug[col][c];
            }
        }
    }
    for (int r = p - 1; r >= 0; --r) {
        double sum = aug[r][p];
        for (int c = r + 1; c < p; ++c) {
            sum -= aug[r][c] * x_out[c];
        }
        x_out[r] = sum / aug[r][r];
        if (!std::isfinite(x_out[r])) {
            return false;
        }
    }
    return true;
}

void refine_params_from_f8(
    const F8& f8,
    double scale,
    double x0,
    double y0,
    double& c_out,
    double& s_out,
    double& u0_out,
    double& v0_out
) noexcept {
    const double tx = static_cast<double>(f8[0]);
    const double ty = static_cast<double>(f8[1]);
    const double cx = static_cast<double>(f8[2]);
    const double cy = static_cast<double>(f8[3]);
    const double theta_rad = static_cast<double>(f8[4]) * (kPi / 180.0);
    const double m = static_cast<double>(f8[5]);
    c_out = std::cos(theta_rad) / m;
    s_out = std::sin(theta_rad) / m;
    const double offset = (scale - 1.0) * 0.5;
    const double dx = (x0 * scale + offset - cx) / scale;
    const double dy = (y0 * scale + offset - cy) / scale;
    u0_out = (tx - offset) / scale + c_out * dx - s_out * dy;
    v0_out = (ty - offset) / scale + s_out * dx + c_out * dy;
}

U16Plane blur5_plane(const U16Plane& src) {
    if (src.height < 5 || src.width < 5) {
        return src;
    }
    U16Plane dst{};
    dst.height = src.height;
    dst.width = src.width;
    dst.data.resize(src.data.size());
    openfocus::of_align_blur5_cpp(src.view(), dst.view());
    return dst;
}

bool refine_gated_one_level(
    const U16Plane& a_blur,
    const U16Plane& b_blur,
    const F8& f_in,
    bool hx,
    bool hy,
    bool rot,
    bool mag,
    double scale,
    const F8& init_f8,
    double long_side,
    const std::array<double, 4>& range_box,
    const std::function<bool()>& is_cancelled,
    F8& out_f8,
    bool& out_cancelled,
    double& out_r_wide,
    bool& out_corr_only_reject
) {
    out_cancelled = false;
    out_r_wide = -1.0;
    out_corr_only_reject = false;

    const int64_t h = a_blur.height;
    const int64_t w = a_blur.width;
    if (std::min(h, w) < kRefineMinLevel) {
        return false;
    }

    const double x0 = static_cast<double>(w - 1) * 0.5;
    const double y0 = static_cast<double>(h - 1) * 0.5;
    const double rad = std::max(x0, y0);
    const double tx = static_cast<double>(f_in[0]);
    const double ty = static_cast<double>(f_in[1]);
    const double cx = static_cast<double>(f_in[2]);
    const double cy = static_cast<double>(f_in[3]);
    const double theta = static_cast<double>(f_in[4]);
    const double m = static_cast<double>(f_in[5]);
    const double offset = (scale - 1.0) * 0.5;

    double c = 1.0;
    double s = 0.0;
    double u0 = 0.0;
    double v0 = 0.0;
    refine_params_from_f8(f_in, scale, x0, y0, c, s, u0, v0);

    const int64_t stepx = std::max<int64_t>(1, (w + kRefineGridX - 1) / kRefineGridX);
    const int64_t stepy = std::max<int64_t>(1, (h + kRefineGridY - 1) / kRefineGridY);
    const int64_t margin = (long_side > static_cast<double>(kRefineRimLongSide))
        ? std::max(kRefineRim, std::min(h, w) / 16)
        : kRefineRim;

    std::vector<float> xs;
    std::vector<float> ys;
    for (int64_t x = margin + stepx / 2; x < w - margin; x += stepx) {
        xs.push_back(static_cast<float>(x));
    }
    for (int64_t y = margin + stepy / 2; y < h - margin; y += stepy) {
        ys.push_back(static_cast<float>(y));
    }
    const size_t n_grid = xs.size() * ys.size();
    if (n_grid < static_cast<size_t>(kRefineMinSamples)) {
        return false;
    }

    std::vector<float> xx(n_grid);
    std::vector<float> yy(n_grid);
    std::vector<double> dx_g(n_grid);
    std::vector<double> dy_g(n_grid);
    for (size_t iy = 0; iy < ys.size(); ++iy) {
        for (size_t ix = 0; ix < xs.size(); ++ix) {
            const size_t idx = iy * xs.size() + ix;
            xx[idx] = xs[ix];
            yy[idx] = ys[iy];
            dx_g[idx] = static_cast<double>(xs[ix]) - x0;
            dy_g[idx] = static_cast<double>(ys[iy]) - y0;
        }
    }

    const ArrayView av_view = a_blur.view();
    const ArrayView bv_view = b_blur.view();
    std::vector<double> a0(3u * n_grid);
    openfocus::of_align_sample_gradient_cpp(
        av_view, xx.data(), yy.data(), static_cast<int64_t>(n_grid), a0.data());

    const int n_params = (hx ? 1 : 0) + (hy ? 1 : 0) + (mag ? 1 : 0) + (rot ? 1 : 0);
    if (n_params == 0) {
        return false;
    }

    bool have_best = false;
    double best_c = c;
    double best_s = s;
    double best_u0 = u0;
    double best_v0 = v0;
    double best_score = -1.0;

    std::vector<float> u_ok;
    std::vector<float> v_ok;
    std::vector<size_t> ok_idx;
    u_ok.reserve(n_grid);
    v_ok.reserve(n_grid);
    ok_idx.reserve(n_grid);
    std::vector<double> b_samp;

    for (int step = 0; step < kRefineMaxSteps; ++step) {
        if (is_cancelled && is_cancelled()) {
            out_cancelled = true;
            return false;
        }
        u_ok.clear();
        v_ok.clear();
        ok_idx.clear();
        for (size_t i = 0; i < n_grid; ++i) {
            const double u = u0 + c * dx_g[i] - s * dy_g[i];
            const double v = v0 + s * dx_g[i] + c * dy_g[i];
            if (u >= 3.0 && v >= 3.0 && u < static_cast<double>(w - 3) && v < static_cast<double>(h - 3)) {
                u_ok.push_back(static_cast<float>(u));
                v_ok.push_back(static_cast<float>(v));
                ok_idx.push_back(i);
            }
        }
        const size_t n_ok = ok_idx.size();
        if (n_ok < static_cast<size_t>(kRefineMinSamples)) {
            break;
        }

        b_samp.resize(3u * n_ok);
        openfocus::of_align_sample_gradient_cpp(
            bv_view, u_ok.data(), v_ok.data(), static_cast<int64_t>(n_ok), b_samp.data());

        double mean_a = 0.0;
        double mean_b = 0.0;
        for (size_t k = 0; k < n_ok; ++k) {
            mean_a += a0[ok_idx[k]];
            mean_b += b_samp[k];
        }
        mean_a /= static_cast<double>(n_ok);
        mean_b /= static_cast<double>(n_ok);

        double aa = 0.0;
        double bb = 0.0;
        double ab = 0.0;
        for (size_t k = 0; k < n_ok; ++k) {
            const double da = a0[ok_idx[k]] - mean_a;
            const double db = b_samp[k] - mean_b;
            aa += da * da;
            bb += db * db;
            ab += da * db;
        }
        if (aa < 1.0 || bb < 1.0) {
            break;
        }
        const double corr = ab / std::sqrt(aa * bb);
        if (!std::isfinite(corr) || corr < kRefineStepCorrFloor || corr <= best_score) {
            break;
        }
        have_best = true;
        best_c = c;
        best_s = s;
        best_u0 = u0;
        best_v0 = v0;
        best_score = corr;
        if (step == kRefineMaxSteps - 1) {
            break;
        }

        const double gain = std::sqrt(aa / bb);
        const double inv_cs2 = 1.0 / (c * c + s * s);
        std::vector<double> cols(static_cast<size_t>(n_params) * n_ok);
        std::vector<double> residual(n_ok);
        double col_mean[4] = {0.0, 0.0, 0.0, 0.0};

        for (size_t k = 0; k < n_ok; ++k) {
            const size_t gi = ok_idx[k];
            const double da = a0[gi] - mean_a;
            const double db = b_samp[k] - mean_b;
            residual[k] = da - db * gain;
            const double ax = a0[n_grid + gi];
            const double ay = a0[2u * n_grid + gi];
            const double bx = b_samp[n_ok + k];
            const double by = b_samp[2u * n_ok + k];
            const double gx = (bx * gain + (c * ax - s * ay) * inv_cs2) * 0.5;
            const double gy = (by * gain + (s * ax + c * ay) * inv_cs2) * 0.5;

            int p = 0;
            if (hx) {
                cols[static_cast<size_t>(p) * n_ok + k] = gx;
                col_mean[p] += gx;
                ++p;
            }
            if (hy) {
                cols[static_cast<size_t>(p) * n_ok + k] = gy;
                col_mean[p] += gy;
                ++p;
            }
            if (mag) {
                const double jm = (gx * dx_g[gi] + gy * dy_g[gi]) / rad;
                cols[static_cast<size_t>(p) * n_ok + k] = jm;
                col_mean[p] += jm;
                ++p;
            }
            if (rot) {
                const double jr = (gy * dx_g[gi] - gx * dy_g[gi]) / rad;
                cols[static_cast<size_t>(p) * n_ok + k] = jr;
                col_mean[p] += jr;
                ++p;
            }
        }
        for (int p = 0; p < n_params; ++p) {
            col_mean[p] /= static_cast<double>(n_ok);
            double* col = cols.data() + static_cast<size_t>(p) * n_ok;
            for (size_t k = 0; k < n_ok; ++k) {
                col[k] -= col_mean[p];
            }
        }

        double gram[16]{};
        double rhs[4]{};
        for (int r = 0; r < n_params; ++r) {
            const double* cr = cols.data() + static_cast<size_t>(r) * n_ok;
            double rh = 0.0;
            for (size_t k = 0; k < n_ok; ++k) {
                rh += cr[k] * residual[k];
            }
            rhs[r] = rh;
            for (int col = r; col < n_params; ++col) {
                const double* cc = cols.data() + static_cast<size_t>(col) * n_ok;
                double dot = 0.0;
                for (size_t k = 0; k < n_ok; ++k) {
                    dot += cr[k] * cc[k];
                }
                gram[r * n_params + col] = dot;
                gram[col * n_params + r] = dot;
            }
        }

        const double cond = sym_cond_number(gram, n_params);
        if (!std::isfinite(cond) || cond > kRefineCondLimit) {
            break;
        }
        if (cond > 1.0e3) {
            double trace = 0.0;
            for (int r = 0; r < n_params; ++r) {
                trace += gram[r * n_params + r];
            }
            const double damp = std::max(1e-6, (trace / static_cast<double>(n_params)) * 1e-4);
            for (int r = 0; r < n_params; ++r) {
                gram[r * n_params + r] += damp;
            }
        }

        double delta[4]{};
        if (!solve_small_linear(gram, rhs, n_params, delta)) {
            break;
        }
        int pick = 0;
        double du = hx ? delta[pick++] : 0.0;
        double dv = hy ? delta[pick++] : 0.0;
        double dc = mag ? (delta[pick++] / rad) : 0.0;
        double ds = rot ? (delta[pick++] / rad) : 0.0;
        const double change = std::hypot(du, dv) + std::hypot(dc, ds) * rad;
        if (!std::isfinite(change) || change < kRefineChangeMin) {
            break;
        }
        if (change > kRefineChangeMax) {
            const double scale_step = kRefineChangeMax / change;
            du *= scale_step;
            dv *= scale_step;
            dc *= scale_step;
            ds *= scale_step;
        }
        u0 += du;
        v0 += dv;
        c += dc;
        s += ds;
        if (!mag) {
            const double norm = std::hypot(c, s) * m;
            if (norm <= 0.0) {
                break;
            }
            c /= norm;
            s /= norm;
        }
        if (!rot) {
            s = std::tan(theta * (kPi / 180.0)) * c;
        }
    }

    if (!have_best) {
        return false;
    }

    const double r_deg = std::atan2(best_s, best_c) * (180.0 / kPi);
    const double cs2 = best_c * best_c + best_s * best_s;
    if (!(cs2 > 1e-12)) {
        return false;
    }
    const double zoom = 1.0 / std::sqrt(cs2);
    const double uc = (tx - offset) / scale - best_u0;
    const double vc = (ty - offset) / scale - best_v0;
    const double out_cx = hx ? ((x0 + (best_c * uc + best_s * vc) / cs2) * scale + offset) : cx;
    const double out_cy = hy ? ((y0 + (best_c * vc - best_s * uc) / cs2) * scale + offset) : cy;

    F8 cand = {
        static_cast<float>(tx),
        static_cast<float>(ty),
        static_cast<float>(out_cx),
        static_cast<float>(out_cy),
        static_cast<float>(rot ? r_deg : theta),
        static_cast<float>(mag ? zoom : m),
        static_cast<float>(mag ? zoom : m),
        1.0f,
    };
    for (float v : cand) {
        if (!std::isfinite(v)) {
            return false;
        }
    }

    if (std::abs(static_cast<double>(cand[2]) - static_cast<double>(init_f8[2])) > range_box[0] * long_side + 1e-6
            || std::abs(static_cast<double>(cand[3]) - static_cast<double>(init_f8[3])) > range_box[1] * long_side + 1e-6
            || std::abs(static_cast<double>(cand[4]) - static_cast<double>(init_f8[4])) > range_box[2] + 1e-6
            || std::abs(static_cast<double>(cand[5]) - static_cast<double>(init_f8[5])) > range_box[3] + 1e-6) {
        return false;
    }

    // Independent half-step offset evaluation grid.
    const float off_x = std::max(0.5f, static_cast<float>(stepx / 2));
    const float off_y = std::max(0.5f, static_cast<float>(stepy / 2));
    std::vector<float> exx(n_grid);
    std::vector<float> eyy(n_grid);
    std::vector<double> xe(n_grid);
    std::vector<double> ye(n_grid);
    for (size_t i = 0; i < n_grid; ++i) {
        exx[i] = xx[i] + off_x;
        eyy[i] = yy[i] + off_y;
        xe[i] = static_cast<double>(exx[i]) - x0;
        ye[i] = static_cast<double>(eyy[i]) - y0;
    }

    double ec = 1.0, es = 0.0, eu0 = 0.0, ev0 = 0.0;
    double wc = 1.0, ws = 0.0, wu0 = 0.0, wv0 = 0.0;
    refine_params_from_f8(cand, scale, x0, y0, ec, es, eu0, ev0);
    refine_params_from_f8(f_in, scale, x0, y0, wc, ws, wu0, wv0);

    std::vector<float> ue_ok;
    std::vector<float> ve_ok;
    std::vector<float> uw_ok;
    std::vector<float> vw_ok;
    std::vector<size_t> both_idx;
    ue_ok.reserve(n_grid);
    ve_ok.reserve(n_grid);
    uw_ok.reserve(n_grid);
    vw_ok.reserve(n_grid);
    both_idx.reserve(n_grid);

    for (size_t i = 0; i < n_grid; ++i) {
        const double ue = eu0 + ec * xe[i] - es * ye[i];
        const double ve = ev0 + es * xe[i] + ec * ye[i];
        const double uw = wu0 + wc * xe[i] - ws * ye[i];
        const double vw = wv0 + ws * xe[i] + wc * ye[i];
        if (ue >= 3.0 && ve >= 3.0 && ue < static_cast<double>(w - 3) && ve < static_cast<double>(h - 3)
                && uw >= 3.0 && vw >= 3.0 && uw < static_cast<double>(w - 3) && vw < static_cast<double>(h - 3)) {
            ue_ok.push_back(static_cast<float>(ue));
            ve_ok.push_back(static_cast<float>(ve));
            uw_ok.push_back(static_cast<float>(uw));
            vw_ok.push_back(static_cast<float>(vw));
            both_idx.push_back(i);
        }
    }

    const size_t n_both = both_idx.size();
    if (n_both < static_cast<size_t>(kRefineMinSamples)) {
        return false;
    }
    const double support = static_cast<double>(n_both) / static_cast<double>(n_grid);
    if (support < kRefineSupportGate) {
        return false;
    }

    std::vector<double> a0e(3u * n_grid);
    openfocus::of_align_sample_gradient_cpp(
        av_view, exx.data(), eyy.data(), static_cast<int64_t>(n_grid), a0e.data());
    std::vector<double> bve(3u * n_both);
    openfocus::of_align_sample_gradient_cpp(
        bv_view, ue_ok.data(), ve_ok.data(), static_cast<int64_t>(n_both), bve.data());
    std::vector<double> bvw(3u * n_both);
    openfocus::of_align_sample_gradient_cpp(
        bv_view, uw_ok.data(), vw_ok.data(), static_cast<int64_t>(n_both), bvw.data());

    double mean_ae = 0.0;
    double mean_re = 0.0;
    double mean_we = 0.0;
    double ex_energy = 0.0;
    double ey_energy = 0.0;
    for (size_t k = 0; k < n_both; ++k) {
        const size_t gi = both_idx[k];
        mean_ae += a0e[gi];
        mean_re += bve[k];
        mean_we += bvw[k];
        const double ax = a0e[n_grid + gi];
        const double ay = a0e[2u * n_grid + gi];
        ex_energy += ax * ax;
        ey_energy += ay * ay;
    }
    const double total_e = ex_energy + ey_energy;
    if (total_e <= 0.0
            || (hx && ex_energy < kRefineTextureShare * total_e)
            || (hy && ey_energy < kRefineTextureShare * total_e)) {
        return false;
    }
    mean_ae /= static_cast<double>(n_both);
    mean_re /= static_cast<double>(n_both);
    mean_we /= static_cast<double>(n_both);

    double aa = 0.0;
    double rr = 0.0;
    double rw = 0.0;
    double ar = 0.0;
    double aw = 0.0;
    for (size_t k = 0; k < n_both; ++k) {
        const double da = a0e[both_idx[k]] - mean_ae;
        const double dr = bve[k] - mean_re;
        const double dw = bvw[k] - mean_we;
        aa += da * da;
        rr += dr * dr;
        rw += dw * dw;
        ar += da * dr;
        aw += da * dw;
    }
    if (aa < 1.0 || rr < 1.0 || rw < 1.0) {
        return false;
    }
    const double r_eval = ar / std::sqrt(aa * rr);
    const double r_wide = aw / std::sqrt(aa * rw);
    out_r_wide = r_wide;
    if (!std::isfinite(r_eval) || !std::isfinite(r_wide)) {
        return false;
    }
    if (r_eval >= kRefineEvalCorrGate && r_eval > r_wide + 1e-6) {
        out_f8 = cand;
        return true;
    }
    out_corr_only_reject = true;
    return false;
}

F8 refine_gated_levels_cpp(
    const U16Pyramid& a_pyr,
    const U16Pyramid& b_pyr,
    const F8& base_in,
    float h_pct,
    float v_pct,
    float rot_deg,
    float mag_pct,
    const F8& init_f8,
    const std::function<bool()>& is_cancelled,
    bool& out_cancelled
) {
    out_cancelled = false;
    const size_t n = std::min(a_pyr.levels.size(), b_pyr.levels.size());
    if (n == 0u || std::min(a_pyr.levels[0].height, a_pyr.levels[0].width) < kRefineMinLevel) {
        return base_in;
    }
    size_t lvl = 0u;
    while (lvl + 1u < n
            && std::max(a_pyr.levels[lvl].height, a_pyr.levels[lvl].width) > kRefineLevelCap) {
        ++lvl;
    }
    if (std::max(a_pyr.levels[lvl].height, a_pyr.levels[lvl].width) > kRefineLevelCap) {
        return base_in;
    }
    const size_t top = (lvl + 1u < n
            && std::min(a_pyr.levels[lvl].height, a_pyr.levels[lvl].width) >= kRefineTopMinSide)
        ? (lvl + 1u)
        : lvl;

    const double long_side = static_cast<double>(
        std::max(a_pyr.levels[0].height, a_pyr.levels[0].width));
    const double rot_cov = std::sin(static_cast<double>(rot_deg) * (kPi / 180.0)) * 0.5;
    const bool fixed_center = (h_pct == 0.0f && v_pct == 0.0f);
    const double bnd_x = fixed_center ? 0.0 : std::max(static_cast<double>(h_pct) / 100.0, rot_cov);
    const double bnd_y = fixed_center ? 0.0 : std::max(static_cast<double>(v_pct) / 100.0, rot_cov);
    const std::array<double, 4> range_box = {
        bnd_x, bnd_y, static_cast<double>(rot_deg), static_cast<double>(mag_pct) / 100.0};

    F8 f = base_in;
    for (int i = static_cast<int>(top); i >= static_cast<int>(lvl); --i) {
        if (is_cancelled && is_cancelled()) {
            out_cancelled = true;
            return f;
        }
        const U16Plane a_b = blur5_plane(a_pyr.levels[static_cast<size_t>(i)]);
        const U16Plane b_b = blur5_plane(b_pyr.levels[static_cast<size_t>(i)]);
        F8 refined = f;
        double r_wide = -1.0;
        bool corr_reject = false;
        const bool ok = refine_gated_one_level(
            a_b, b_b, f,
            h_pct > 0.0f, v_pct > 0.0f, rot_deg > 0.0f, mag_pct > 0.0f,
            std::pow(2.0, static_cast<double>(i)),
            init_f8, long_side, range_box,
            is_cancelled, refined, out_cancelled, r_wide, corr_reject);
        if (out_cancelled) {
            return f;
        }
        if (ok) {
            f = refined;
        } else if (!corr_reject || r_wide < kRefineEvalCorrGate) {
            break;
        }
    }
    return f;
}

bool align_pair_wide_cpp(
    const U16Pyramid& a_pyr,
    const U16Pyramid& b_pyr,
    const F8* initial_f8,
    const NativeOpenFocusAlignOptions& opts,
    int n_threads,
    const std::function<bool()>& is_cancelled,
    F8& out_f8,
    bool& out_cancelled
) {
    out_cancelled = false;
    const size_t n = std::min(a_pyr.levels.size(), b_pyr.levels.size());
    if (n == 0u || std::min(a_pyr.levels[0].height, a_pyr.levels[0].width) < 2) {
        return false;
    }

    F8 base = (initial_f8 != nullptr) ? *initial_f8 : kIdentityF8;
    const bool fixed_center = (opts.max_shift_x_pct == 0.0f && opts.max_shift_y_pct == 0.0f);
    const float cx = static_cast<float>(a_pyr.levels[0].width - 1) * 0.5f;
    const float cy = static_cast<float>(a_pyr.levels[0].height - 1) * 0.5f;
    float tx = 0.0f;
    float ty = 0.0f;
    map_point_f32(gpu_params_f8(base), cx, cy, tx, ty);
    base[0] = tx;
    base[1] = ty;
    base[2] = cx;
    base[3] = cy;
    const F8 init_f8 = base;

    for (int lvl = static_cast<int>(n) - 1; lvl >= 0; --lvl) {
        if (is_cancelled && is_cancelled()) {
            out_cancelled = true;
            return false;
        }
        const float s = std::pow(0.5f, static_cast<float>(lvl));
        const U16Plane& A = a_pyr.levels[static_cast<size_t>(lvl)];
        const U16Plane& B = b_pyr.levels[static_cast<size_t>(lvl)];

        F8 base_lvl = base;
        for (size_t k = 0; k < 4u; ++k) {
            base_lvl[k] = base[k] * s;
        }

        const double dim_lvl = static_cast<double>(std::max(A.height, A.width));
        double sfx = 0.0;
        double sfy = 0.0;
        float mag_rng = 0.0f;
        float rot_rng = 0.0f;
        if (lvl == static_cast<int>(n) - 1) {
            sfx = fixed_center ? 0.0 : static_cast<double>(opts.max_shift_x_pct) / 100.0;
            sfy = fixed_center ? 0.0 : static_cast<double>(opts.max_shift_y_pct) / 100.0;
            mag_rng = opts.max_mag_pct / 100.0f;
            rot_rng = opts.max_rot_deg;
        } else {
            const double step_lvl = 2.5 / dim_lvl;
            sfx = (opts.max_shift_x_pct == 0.0f)
                ? 0.0
                : std::min(static_cast<double>(opts.max_shift_x_pct) / 100.0, step_lvl);
            sfy = (opts.max_shift_y_pct == 0.0f)
                ? 0.0
                : std::min(static_cast<double>(opts.max_shift_y_pct) / 100.0, step_lvl);
            mag_rng = (opts.max_mag_pct == 0.0f)
                ? 0.0f
                : static_cast<float>(std::min(static_cast<double>(opts.max_mag_pct) / 100.0, 5.0 / dim_lvl));
            rot_rng = (opts.max_rot_deg == 0.0f)
                ? 0.0f
                : static_cast<float>(std::min(static_cast<double>(opts.max_rot_deg), (5.0 / dim_lvl) * (180.0 / kPi)));
        }

        const double rot_cov = std::sin(static_cast<double>(rot_rng) * (kPi / 180.0)) * 0.5;
        if (!fixed_center) {
            sfx = (opts.max_shift_x_pct > 0.0f) ? std::max(sfx, rot_cov) : 0.0;
            sfy = (opts.max_shift_y_pct > 0.0f) ? std::max(sfy, rot_cov) : 0.0;
        }

        const std::array<float, 4> rng = {
            static_cast<float>(sfx),
            static_cast<float>(sfy),
            mag_rng,
            rot_rng,
        };

        int level_grid = (lvl < static_cast<int>(n) - 1 && opts.gated_refine)
            ? std::min(opts.grid_half, 2)
            : opts.grid_half;
        if (rot_rng == 0.0f && mag_rng == 0.0f) {
            const float radius = static_cast<float>(std::max(sfx, sfy))
                * static_cast<float>(std::max(A.height, A.width) / 2) * 2.0f;
            level_grid = std::max(level_grid, static_cast<int>(std::ceil(radius)));
        }

        F8 init_lvl = init_f8;
        for (size_t k = 0; k < 4u; ++k) {
            init_lvl[k] = init_f8[k] * s;
        }

        const float level_coef = opts.gated_refine ? 0.5f : 0.2f;
        F8 solved_lvl = base_lvl;
        const bool ok = grid_level_4d_cpp(
            A, B, base_lvl, rng, level_coef, level_grid, opts.divisor, opts.max_rounds, n_threads,
            (initial_f8 != nullptr) ? &init_lvl : nullptr,
            is_cancelled, solved_lvl, out_cancelled);
        if (!ok) {
            return false;
        }
        base = solved_lvl;
        for (size_t k = 0; k < 4u; ++k) {
            base[k] = solved_lvl[k] / s;
        }
    }

    if (opts.gated_refine) {
        base = refine_gated_levels_cpp(
            a_pyr, b_pyr, base,
            opts.max_shift_x_pct, opts.max_shift_y_pct, opts.max_rot_deg, opts.max_mag_pct,
            init_f8, is_cancelled, out_cancelled);
        if (out_cancelled) {
            return false;
        }
    }

    out_f8 = base;
    return true;
}

void warp_u16_plane(const U16Plane& src, const F8& f8, int n_threads, U16Plane& dst) {
    dst.height = src.height;
    dst.width = src.width;
    dst.data.resize(src.data.size());
    if (is_identity_f8(f8)) {
        std::memcpy(dst.data.data(), src.data.data(), src.data.size() * sizeof(uint16_t));
        return;
    }
    const UvFields f = gpu_params_f8(f8);
    const ArrayView sv = src.view();
    const ArrayView dv = dst.view();
    const int threads = (src.height * src.width >= 262144) ? std::max(1, n_threads) : 1;
    if (threads > 1 && src.height >= 64) {
        openfocus::parallel_bands(src.height, 64, threads, [&](int64_t y0, int64_t y1) {
            openfocus::of_align_warp_alignment_int_rows_cpp(
                sv, dv, f.tx, f.ty, f.cx, f.cy, f.p08, f.p0c, f.p18, f.p1c, y0, y1, false);
        });
    } else {
        openfocus::of_align_warp_alignment_int_rows_cpp(
            sv, dv, f.tx, f.ty, f.cx, f.cy, f.p08, f.p0c, f.p18, f.p1c, 0, src.height, false);
    }
}

}  // namespace

NativeOpenFocusAlignResult solve_tiff_stack_openfocus(
    const std::vector<TiffFrameSpec>& specs,
    int itemsize,
    int64_t height,
    int64_t width,
    int n_threads,
    const NativeOpenFocusAlignOptions& opts,
    const std::function<bool()>& is_cancelled,
    const std::function<void(int, int)>& on_progress,
    std::vector<std::array<double, 3>>* out_exposure_means,
    bool exposure_match_rgb
) {
    const size_t count = specs.size();
    NativeOpenFocusAlignResult result{};
    result.minv.assign(count * 9u, 0.0);
    for (size_t i = 0u; i < count; ++i) {
        set_identity_mat3(result.minv.data() + i * 9u);
    }
    if (out_exposure_means != nullptr) {
        out_exposure_means->assign(count, std::array<double, 3>{0.0, 0.0, 0.0});
    }
    if (count < 2u || height < 16 || width < 16) {
        return result;
    }
    if (itemsize != 1 && itemsize != 2) {
        throw std::invalid_argument("solve_tiff_stack_openfocus: itemsize must be 1 or 2");
    }

    auto cancelled_now = [&]() -> bool {
        return is_cancelled && is_cancelled();
    };
    if (cancelled_now()) {
        result.cancelled = true;
        return result;
    }

    const int threads = std::max(1, n_threads);
    const size_t frame_bytes = static_cast<size_t>(height) * static_cast<size_t>(width)
        * 3u * static_cast<size_t>(itemsize);
    std::vector<uint8_t> raw_buf(frame_bytes);

    int downsize_steps = 0;
    int64_t wh = height;
    int64_t ww = width;
    while (std::max(wh, ww) > kMaxWorkDim && std::min(wh, ww) >= 256) {
        wh = (wh + 1) / 2;
        ww = (ww + 1) / 2;
        ++downsize_steps;
    }
    const double work_scale = std::pow(2.0, static_cast<double>(downsize_steps));

    const size_t ref_idx = count / 2u;
    result.ref_frame = ref_idx;
    double ref_gray_mean = 0.0;

    auto load_frame = [&](size_t frame_idx, U16Plane& out_gray, bool& out_uniform) {
        openfocus::read_rgb_tiff_into(
            specs[frame_idx], raw_buf.data(), frame_bytes, itemsize, height, width, threads, true);
        if (out_exposure_means != nullptr) {
            (*out_exposure_means)[frame_idx] = openfocus::native_exposure::compute_frame_rgb_means(
                raw_buf.data(), itemsize, height, width, exposure_match_rgb, threads);
        }
        double curr_mean = 0.0;
        rgb_to_work_gray16(
            raw_buf.data(), itemsize, height, width, downsize_steps, threads,
            out_gray, out_uniform, curr_mean);
        if (frame_idx == ref_idx) {
            ref_gray_mean = curr_mean;
        } else if (!out_uniform) {
            normalize_gray16_mean_inplace(out_gray, curr_mean, ref_gray_mean);
        }
    };

    const int total_pairs = static_cast<int>(count - 1u);
    int done_pairs = 0;

    U16Plane anchor_gray;
    bool anchor_uniform = false;
    load_frame(ref_idx, anchor_gray, anchor_uniform);
    if (cancelled_now()) {
        result.cancelled = true;
        return result;
    }
    U16Pyramid anchor_pyr = build_u16_pyramid(anchor_gray, opts.min_dim, threads);

    std::vector<F8> work_f8s(count, kIdentityF8);
    U16Plane warp_scratch;

    auto solve_chain_step = [&](
        const U16Plane& prev_gray,
        const U16Pyramid& prev_pyr,
        const F8& prev_f8,
        const double* prev_minv,
        size_t curr_idx,
        bool need_next_warp,
        U16Plane& next_prev_gray,
        U16Pyramid& next_prev_pyr
    ) -> bool {
        if (cancelled_now()) {
            result.cancelled = true;
            return false;
        }
        U16Plane curr_gray;
        bool curr_uniform = false;
        load_frame(curr_idx, curr_gray, curr_uniform);
        if (cancelled_now()) {
            result.cancelled = true;
            return false;
        }

        double* dst_minv = result.minv.data() + curr_idx * 9u;
        F8 solved_f8 = prev_f8;
        bool solved_ok = false;

        if (curr_uniform || anchor_uniform) {
            solved_f8 = prev_f8;
            std::memcpy(dst_minv, prev_minv, sizeof(double) * 9u);
            result.fallback_pairs += 1u;
        } else if (planes_equal(prev_gray, curr_gray)) {
            // prev_gray is already in anchor coordinate space, so raw curr_gray
            // matching it pixel-for-pixel requires the identity transform.
            solved_f8 = kIdentityF8;
            set_identity_mat3(dst_minv);
            result.converged_pairs += 1u;
            solved_ok = true;
        } else {
            U16Pyramid curr_pyr = build_u16_pyramid(curr_gray, opts.min_dim, threads);
            bool cancelled = false;
            F8 cand_f8 = prev_f8;
            if (align_pair_wide_cpp(
                    prev_pyr, curr_pyr, &prev_f8, opts, threads, is_cancelled, cand_f8, cancelled)) {
                const F8 full_f8 = scale_f8_to_full(cand_f8, work_scale);
                double cand_minv[9];
                f8_to_inverse_matrix(full_f8, cand_minv);
                if (check_motion_bounds(cand_minv, height, width)) {
                    solved_f8 = cand_f8;
                    std::memcpy(dst_minv, cand_minv, sizeof(double) * 9u);
                    result.converged_pairs += 1u;
                    solved_ok = true;
                }
            }
            if (cancelled || cancelled_now()) {
                result.cancelled = true;
                return false;
            }
            if (!solved_ok) {
                // Fallback: try direct alignment against anchor frame.
                F8 direct_f8 = kIdentityF8;
                if (align_pair_wide_cpp(
                        anchor_pyr, curr_pyr, nullptr, opts, threads, is_cancelled, direct_f8, cancelled)) {
                    const F8 full_f8 = scale_f8_to_full(direct_f8, work_scale);
                    double cand_minv[9];
                    f8_to_inverse_matrix(full_f8, cand_minv);
                    if (check_motion_bounds(cand_minv, height, width)) {
                        solved_f8 = direct_f8;
                        std::memcpy(dst_minv, cand_minv, sizeof(double) * 9u);
                        result.converged_pairs += 1u;
                        solved_ok = true;
                    }
                }
                if (cancelled || cancelled_now()) {
                    result.cancelled = true;
                    return false;
                }
            }
            if (!solved_ok) {
                solved_f8 = prev_f8;
                std::memcpy(dst_minv, prev_minv, sizeof(double) * 9u);
                result.fallback_pairs += 1u;
            }
        }

        work_f8s[curr_idx] = solved_f8;
        if (need_next_warp && !curr_uniform) {
            warp_u16_plane(curr_gray, solved_f8, threads, warp_scratch);
            next_prev_gray = warp_scratch;
            next_prev_pyr = build_u16_pyramid(next_prev_gray, opts.min_dim, threads);
        }

        done_pairs += 1;
        if (on_progress) {
            on_progress(done_pairs, total_pairs);
        }
        if (cancelled_now()) {
            result.cancelled = true;
            return false;
        }
        return true;
    };

    // Backward sweep: ref_idx - 1 .. 0
    if (ref_idx > 0u) {
        const U16Plane* prev_gray_ptr = &anchor_gray;
        const U16Pyramid* prev_pyr_ptr = &anchor_pyr;
        U16Plane owned_gray;
        U16Pyramid owned_pyr;
        for (size_t step = 0u; step < ref_idx; ++step) {
            const size_t idx = ref_idx - 1u - step;
            const bool need_warp = (idx > 0u);
            U16Plane next_gray;
            U16Pyramid next_pyr;
            if (!solve_chain_step(
                    *prev_gray_ptr, *prev_pyr_ptr,
                    work_f8s[idx + 1u], result.minv.data() + (idx + 1u) * 9u,
                    idx, need_warp, next_gray, next_pyr)) {
                return result;
            }
            if (need_warp && !next_gray.empty()) {
                owned_gray = std::move(next_gray);
                owned_pyr = std::move(next_pyr);
                prev_gray_ptr = &owned_gray;
                prev_pyr_ptr = &owned_pyr;
            }
        }
    }

    // Forward sweep: ref_idx + 1 .. count - 1
    if (ref_idx + 1u < count) {
        const U16Plane* prev_gray_ptr = &anchor_gray;
        const U16Pyramid* prev_pyr_ptr = &anchor_pyr;
        U16Plane owned_gray;
        U16Pyramid owned_pyr;
        for (size_t idx = ref_idx + 1u; idx < count; ++idx) {
            const bool need_warp = (idx + 1u < count);
            U16Plane next_gray;
            U16Pyramid next_pyr;
            if (!solve_chain_step(
                    *prev_gray_ptr, *prev_pyr_ptr,
                    work_f8s[idx - 1u], result.minv.data() + (idx - 1u) * 9u,
                    idx, need_warp, next_gray, next_pyr)) {
                return result;
            }
            if (need_warp && !next_gray.empty()) {
                owned_gray = std::move(next_gray);
                owned_pyr = std::move(next_pyr);
                prev_gray_ptr = &owned_gray;
                prev_pyr_ptr = &owned_pyr;
            }
        }
    }

    return result;
}

}  // namespace native_align
}  // namespace openfocus
