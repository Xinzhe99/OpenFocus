#include "gauss_pyramid.hpp"
#include "thread_pool.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <memory>
#include <stdexcept>

#pragma STDC FP_CONTRACT OFF

namespace openfocus {
namespace {

constexpr int64_t kRowBand = 64;
constexpr double kGaussExp = 1.1272533795056316;
constexpr double kGaussDenSqrt = 1.6694144309040668;  // sqrt(2.786944542111349)
constexpr int kCurveSize = 1000;
constexpr float kInv65535 = 1.0f / 65535.0f;
constexpr float kThird = 0.3333f;

inline uint16_t f32_to_u16_round(float v) {
    const float r = v + 0.5f;
    if (r <= 0.0f) return 0;
    if (r >= 65535.0f) return 65535;
    return static_cast<uint16_t>(static_cast<int32_t>(r));
}

inline uint16_t f32_255_to_u16(float v) {
    const float s = v * 257.0f;
    if (s <= 0.0f) return 0;
    if (s >= 65535.0f) return 65535;
    return static_cast<uint16_t>(std::lrintf(s));
}

std::vector<float> build_gamma_lut(double exponent) {
    std::vector<float> lut(kCurveSize);
    for (int i = 0; i < kCurveSize; ++i) {
        const double x = static_cast<double>(i) / static_cast<double>(kCurveSize - 1);
        lut[static_cast<size_t>(i)] = static_cast<float>(std::pow(x, exponent));
    }
    return lut;
}

inline float interp_lut(const float* lut, float x) {
    const float xf = x < 0.0f ? 0.0f : (x > 1.0f ? 1.0f : x);
    const float pos = xf * static_cast<float>(kCurveSize - 1);
    const int ix = static_cast<int>(pos);
    if (ix >= kCurveSize - 1) return lut[kCurveSize - 1];
    const float delta = pos - static_cast<float>(ix);
    if (delta == 0.0f) return lut[ix];
    return (1.0f - delta) * lut[ix] + delta * lut[ix + 1];
}

struct AxisTap {
    int32_t idx;
    float weight;
};

void build_axis_plan(GaussAxisPlan& plan, int64_t in_len, int64_t out_len, bool gauss_kernel) {
    plan.in_len = in_len;
    plan.out_len = out_len;
    if (out_len == in_len) {
        plan.max_taps = 1;
        plan.indices.resize(static_cast<size_t>(out_len));
        plan.weights.resize(static_cast<size_t>(out_len));
        for (int64_t o = 0; o < out_len; ++o) {
            plan.indices[static_cast<size_t>(o)] = static_cast<int32_t>(o);
            plan.weights[static_cast<size_t>(o)] = 1.0f;
        }
        return;
    }
    double scale;
    double kscale;
    if (out_len < in_len) {
        scale = (out_len == (in_len + 1) / 2) ? 2.0
              : (static_cast<double>(in_len) / static_cast<double>(out_len));
        kscale = std::max(1.0, scale);
    } else {
        scale = (in_len == (out_len + 1) / 2) ? 0.5
              : (static_cast<double>(in_len) / static_cast<double>(out_len));
        kscale = 1.0;
    }
    const double rad = gauss_kernel ? (2.0 * kscale) : (0.999 * kscale);
    std::vector<std::vector<AxisTap>> rows(static_cast<size_t>(out_len));
    int32_t max_taps = 1;
    for (int64_t o = 0; o < out_len; ++o) {
        const double center = (static_cast<double>(o) + 0.5) * scale - 0.5;
        const int64_t lo = std::max<int64_t>(
            0, static_cast<int64_t>(std::ceil(center - rad)));
        const int64_t hi = std::min<int64_t>(
            in_len - 1, static_cast<int64_t>(std::floor(center + rad)));
        auto& row = rows[static_cast<size_t>(o)];
        double wsum = 0.0;
        std::vector<std::pair<int32_t, double>> raw_taps;
        if (lo <= hi) {
            for (int64_t i = lo; i <= hi; ++i) {
                const double d = std::fabs(static_cast<double>(i) - center);
                const double x = d / kscale;
                double w;
                if (gauss_kernel) {
                    w = (x <= 2.0)
                        ? (std::exp(-(x * x) * kGaussExp) / kGaussDenSqrt)
                        : 0.0;
                } else {
                    w = std::max(0.0, 1.0 - d / kscale);
                }
                if (w > 0.0) {
                    raw_taps.push_back({static_cast<int32_t>(i), w});
                    wsum += w;
                }
            }
        }
        if (raw_taps.empty() || wsum <= 0.0) {
            const int64_t nearest = std::max<int64_t>(
                0, std::min<int64_t>(in_len - 1, static_cast<int64_t>(std::llround(center))));
            row.clear();
            row.push_back({static_cast<int32_t>(nearest), 1.0f});
        } else {
            row.reserve(raw_taps.size());
            for (const auto& t : raw_taps) {
                row.push_back({t.first, static_cast<float>(t.second / wsum)});
            }
        }
        max_taps = std::max<int32_t>(max_taps, static_cast<int32_t>(row.size()));
    }
    plan.max_taps = max_taps;
    const size_t total = static_cast<size_t>(out_len) * static_cast<size_t>(max_taps);
    plan.indices.assign(total, 0);
    plan.weights.assign(total, 0.0f);
    for (int64_t o = 0; o < out_len; ++o) {
        const auto& row = rows[static_cast<size_t>(o)];
        const size_t base = static_cast<size_t>(o) * static_cast<size_t>(max_taps);
        for (size_t t = 0; t < row.size(); ++t) {
            plan.indices[base + t] = row[t].idx;
            plan.weights[base + t] = row[t].weight;
        }
    }
}

void convert_frame_to_u16(const ArrayView& frame, uint16_t* dst,
                          int64_t height, int64_t width, int64_t channels,
                          int num_threads, bool is_8bit) {
    const int64_t row_elems = width * channels;
    const bool packed = (frame.ndim == 2 && frame.stride[1] == 1)
        || (frame.ndim == 3 && frame.stride[2] == 1 && frame.stride[1] == channels);
    parallel_bands(height, kRowBand, num_threads, [&](int64_t y0, int64_t y1) {
        for (int64_t y = y0; y < y1; ++y) {
            uint16_t* out = dst + y * row_elems;
            if (packed) {
                if (frame.itemsize == 1) {
                    const auto* row = static_cast<const uint8_t*>(frame.data) + y * frame.stride[0];
                    for (int64_t i = 0; i < row_elems; ++i) {
                        out[i] = static_cast<uint16_t>(is_8bit
                            ? (static_cast<uint32_t>(row[i]) << 8)
                            : (static_cast<uint32_t>(row[i]) * 257u));
                    }
                } else if (frame.itemsize == 2) {
                    const auto* row = static_cast<const uint16_t*>(frame.data) + y * frame.stride[0];
                    std::memcpy(out, row, static_cast<size_t>(row_elems) * sizeof(uint16_t));
                } else if (frame.itemsize == 4 && !frame.is_float) {
                    const auto* row = static_cast<const int32_t*>(frame.data) + y * frame.stride[0];
                    for (int64_t i = 0; i < row_elems; ++i) {
                        const int32_t v = row[i];
                        out[i] = static_cast<uint16_t>(v <= 0 ? 0 : (v >= 65535 ? 65535 : v));
                    }
                } else {
                    const auto* row = static_cast<const float*>(frame.data) + y * frame.stride[0];
                    for (int64_t i = 0; i < row_elems; ++i) {
                        out[i] = f32_255_to_u16(row[i]);
                    }
                }
            } else {
                for (int64_t x = 0; x < width; ++x) {
                    for (int64_t c = 0; c < channels; ++c) {
                        const int64_t off = y * frame.stride[0] + x * frame.stride[1]
                                + (frame.ndim == 3 ? c * frame.stride[2] : 0);
                        uint16_t v = 0;
                        if (frame.itemsize == 1) {
                            const uint32_t u = static_cast<uint32_t>(
                                static_cast<const uint8_t*>(frame.data)[off]);
                            v = static_cast<uint16_t>(is_8bit ? (u << 8) : (u * 257u));
                        } else if (frame.itemsize == 2) {
                            v = static_cast<const uint16_t*>(frame.data)[off];
                        } else if (frame.itemsize == 4 && !frame.is_float) {
                            const int32_t iv = static_cast<const int32_t*>(frame.data)[off];
                            v = static_cast<uint16_t>(iv <= 0 ? 0 : (iv >= 65535 ? 65535 : iv));
                        } else {
                            v = f32_255_to_u16(static_cast<const float*>(frame.data)[off]);
                        }
                        out[x * channels + c] = v;
                    }
                }
            }
        }
    });
}

inline void merge_level_row_u16(
    uint16_t* arow, const uint16_t* irow, const uint16_t* drow,
    int64_t width, int64_t channels,
    int32_t base, int32_t step32, int32_t neg_step
) {
    for (int64_t x = 0; x < width; ++x) {
        const int32_t delta = static_cast<int32_t>(drow[x]) - base;
        if (delta >= 0) {
            if (delta <= step32) {
                for (int64_t c = 0; c < channels; ++c) {
                    arow[x * channels + c] = irow[x * channels + c];
                }
            }
        } else if (delta > neg_step) {
            const int32_t w = 1024 - static_cast<int32_t>((static_cast<int64_t>(-delta) << 10) / step32);
            if (w > 0) {
                const int32_t iw = 1024 - w;
                for (int64_t c = 0; c < channels; ++c) {
                    const int32_t old_v = arow[x * channels + c];
                    const int32_t new_v = irow[x * channels + c];
                    arow[x * channels + c] = static_cast<uint16_t>((old_v * iw + new_v * w) >> 10);
                }
            }
        }
    }
}

void merge_level_band_u16(
    uint16_t* acc, const uint16_t* img, const uint16_t* depth,
    int64_t height, int64_t width, int64_t channels,
    int64_t index, int64_t step, int num_threads
) {
    if (index == 0) {
        std::memcpy(acc, img, static_cast<size_t>(height * width * channels) * sizeof(uint16_t));
        return;
    }
    const int32_t base = static_cast<int32_t>(step * index);
    const int32_t step32 = static_cast<int32_t>(step);
    const int32_t neg_step = -step32;
    parallel_bands(height, kRowBand, num_threads, [&](int64_t y0, int64_t y1) {
        for (int64_t y = y0; y < y1; ++y) {
            merge_level_row_u16(acc + y * width * channels, img + y * width * channels,
                                depth + y * width, width, channels, base, step32, neg_step);
        }
    });
}

}  // namespace

GaussAxisPlan make_gauss_axis_plan(int64_t in_len, int64_t out_len, bool corner_aligned) {
    (void)corner_aligned;
    GaussAxisPlan plan;
    build_axis_plan(plan, in_len, out_len, true);
    return plan;
}

GaussAxisPlan make_bilinear_axis_plan(int64_t in_len, int64_t out_len) {
    GaussAxisPlan plan;
    build_axis_plan(plan, in_len, out_len, false);
    return plan;
}

std::vector<std::pair<int64_t, int64_t>> gauss_pyramid_dims(int64_t height, int64_t width, int64_t min_size) {
    std::vector<std::pair<int64_t, int64_t>> dims;
    dims.emplace_back(height, width);
    int64_t h = height, w = width;
    while (true) {
        if (static_cast<double>(h) < static_cast<double>(min_size) * 0.5
                || static_cast<double>(w) * 0.5 < static_cast<double>(min_size)) {
            break;
        }
        const int64_t nh = (h + 1) / 2;
        const int64_t nw = (w + 1) / 2;
        if (nh == h && nw == w) {
            break;
        }
        h = nh;
        w = nw;
        dims.emplace_back(h, w);
    }
    return dims;
}



void gauss_resample_u16(
    const uint16_t* src, int64_t sh, int64_t sw, int64_t channels,
    uint16_t* dst, int64_t dh, int64_t dw,
    const GaussAxisPlan& v_plan, const GaussAxisPlan& h_plan,
    std::vector<float>& tmp_vert, int num_threads
) {
    if (sh == dh && sw == dw) {
        if (dst != src) {
            std::memcpy(dst, src, static_cast<size_t>(sh * sw * channels) * sizeof(uint16_t));
        }
        return;
    }
    const int64_t src_row_elems = sw * channels;
    const int64_t dst_row_elems = dw * channels;
    (void)tmp_vert;
    const int32_t vt = v_plan.max_taps;
    const int32_t ht = h_plan.max_taps;
    const int32_t* vi = v_plan.indices.data();
    const float* vw = v_plan.weights.data();
    const int32_t* hi = h_plan.indices.data();
    const float* hw = h_plan.weights.data();

    parallel_bands(dh, kRowBand, num_threads, [&](int64_t y0, int64_t y1) {
        std::unique_ptr<float[]> vtmp(new float[static_cast<size_t>((y1 - y0) * src_row_elems)]);
        for (int64_t y = y0; y < y1; ++y) {
            float* vrow = vtmp.get() + (y - y0) * src_row_elems;
            const size_t vbase = static_cast<size_t>(y) * static_cast<size_t>(vt);
            for (int64_t i = 0; i < src_row_elems; ++i) {
                float acc = 0.0f;
                for (int32_t t = 0; t < vt; ++t) {
                    const uint16_t* r = src + static_cast<int64_t>(vi[vbase + t]) * src_row_elems;
                    acc += static_cast<float>(r[i]) * vw[vbase + t];
                }
                vrow[i] = acc;
            }
            uint16_t* drow = dst + y * dst_row_elems;
            for (int64_t x = 0; x < dw; ++x) {
                const size_t hbase = static_cast<size_t>(x) * static_cast<size_t>(ht);
                for (int64_t c = 0; c < channels; ++c) {
                    float acc = 0.0f;
                    for (int32_t t = 0; t < ht; ++t) {
                        const int64_t xi = hi[hbase + t];
                        acc += vrow[xi * channels + c] * hw[hbase + t];
                    }
                    drow[x * channels + c] = f32_to_u16_round(acc);
                }
            }
        }
    });
}

void gauss_resample_f32(
    const float* src, int64_t sh, int64_t sw, int64_t channels,
    float* dst, int64_t dh, int64_t dw,
    const GaussAxisPlan& v_plan, const GaussAxisPlan& h_plan,
    std::vector<float>& tmp_vert, int num_threads
) {
    if (sh == dh && sw == dw) {
        if (dst != src) {
            std::memcpy(dst, src, static_cast<size_t>(sh * sw * channels) * sizeof(float));
        }
        return;
    }
    const int64_t src_row_elems = sw * channels;
    const int64_t dst_row_elems = dw * channels;
    (void)tmp_vert;
    const int32_t vt = v_plan.max_taps;
    const int32_t ht = h_plan.max_taps;
    const int32_t* vi = v_plan.indices.data();
    const float* vw = v_plan.weights.data();
    const int32_t* hi = h_plan.indices.data();
    const float* hw = h_plan.weights.data();

    parallel_bands(dh, kRowBand, num_threads, [&](int64_t y0, int64_t y1) {
        std::unique_ptr<float[]> vtmp(new float[static_cast<size_t>((y1 - y0) * src_row_elems)]);
        for (int64_t y = y0; y < y1; ++y) {
            float* vrow = vtmp.get() + (y - y0) * src_row_elems;
            const size_t vbase = static_cast<size_t>(y) * static_cast<size_t>(vt);
            for (int64_t i = 0; i < src_row_elems; ++i) {
                float acc = 0.0f;
                for (int32_t t = 0; t < vt; ++t) {
                    const float* r = src + static_cast<int64_t>(vi[vbase + t]) * src_row_elems;
                    acc += r[i] * vw[vbase + t];
                }
                vrow[i] = acc;
            }
            float* drow = dst + y * dst_row_elems;
            for (int64_t x = 0; x < dw; ++x) {
                const size_t hbase = static_cast<size_t>(x) * static_cast<size_t>(ht);
                for (int64_t c = 0; c < channels; ++c) {
                    float acc = 0.0f;
                    for (int32_t t = 0; t < ht; ++t) {
                        const int64_t xi = hi[hbase + t];
                        acc += vrow[xi * channels + c] * hw[hbase + t];
                    }
                    drow[x * channels + c] = acc;
                }
            }
        }
    });
}

void gauss_resample_u16_to_f32(
    const uint16_t* src, int64_t sh, int64_t sw, int64_t channels,
    float* dst, int64_t dh, int64_t dw,
    const GaussAxisPlan& v_plan, const GaussAxisPlan& h_plan,
    std::vector<float>& tmp_vert, int num_threads
) {
    if (sh == dh && sw == dw) {
        const size_t n = static_cast<size_t>(sh * sw * channels);
        for (size_t i = 0; i < n; ++i) {
            dst[i] = static_cast<float>(src[i]);
        }
        return;
    }
    const int64_t src_row_elems = sw * channels;
    const int64_t dst_row_elems = dw * channels;
    (void)tmp_vert;
    const int32_t vt = v_plan.max_taps;
    const int32_t ht = h_plan.max_taps;
    const int32_t* vi = v_plan.indices.data();
    const float* vw = v_plan.weights.data();
    const int32_t* hi = h_plan.indices.data();
    const float* hw = h_plan.weights.data();

    parallel_bands(dh, kRowBand, num_threads, [&](int64_t y0, int64_t y1) {
        std::unique_ptr<float[]> vtmp(new float[static_cast<size_t>((y1 - y0) * src_row_elems)]);
        for (int64_t y = y0; y < y1; ++y) {
            float* vrow = vtmp.get() + (y - y0) * src_row_elems;
            const size_t vbase = static_cast<size_t>(y) * static_cast<size_t>(vt);
            for (int64_t i = 0; i < src_row_elems; ++i) {
                float acc = 0.0f;
                for (int32_t t = 0; t < vt; ++t) {
                    const uint16_t* r = src + static_cast<int64_t>(vi[vbase + t]) * src_row_elems;
                    acc += static_cast<float>(r[i]) * vw[vbase + t];
                }
                vrow[i] = acc;
            }
            float* drow = dst + y * dst_row_elems;
            for (int64_t x = 0; x < dw; ++x) {
                const size_t hbase = static_cast<size_t>(x) * static_cast<size_t>(ht);
                for (int64_t c = 0; c < channels; ++c) {
                    float acc = 0.0f;
                    for (int32_t t = 0; t < ht; ++t) {
                        const int64_t xi = hi[hbase + t];
                        acc += vrow[xi * channels + c] * hw[hbase + t];
                    }
                    drow[x * channels + c] = acc;
                }
            }
        }
    });
}

OpenFocusCGammaSession::OpenFocusCGammaSession(
    int64_t height, int64_t width, int64_t channels,
    double smoothing, bool track_winner, int num_threads, bool is_8bit
) : height_(height), width_(width), channels_(channels),
    track_winner_(track_winner), is_8bit_(is_8bit) {
    (void)num_threads;
    if (height <= 0 || width <= 0 || (channels != 1 && channels != 3 && channels != 4)) {
        throw std::invalid_argument("OpenFocusCGammaSession requires valid (H, W) and 1, 3, or 4 channels");
    }
    dims_ = gauss_pyramid_dims(height, width, 16);
    const size_t nlev = dims_.size();
    down_v_.resize(nlev > 0 ? nlev - 1 : 0);
    down_h_.resize(nlev > 0 ? nlev - 1 : 0);
    up_v_.resize(nlev > 0 ? nlev - 1 : 0);
    up_h_.resize(nlev > 0 ? nlev - 1 : 0);
    curves_.resize(nlev > 0 ? nlev - 1 : 0);
    accum_.resize(nlev);
    max_diff_.resize(nlev > 0 ? nlev - 1 : 0);

    const double s = std::max(0.0, std::min(14.0, smoothing));
    for (size_t l = 0; l < nlev; ++l) {
        const auto [lh, lw] = dims_[l];
        accum_[l].assign(static_cast<size_t>(lh * lw * (channels + 1)), 0.0f);
        if (l + 1 < nlev) {
            const auto [nh, nw] = dims_[l + 1];
            down_v_[l] = make_gauss_axis_plan(lh, nh, true);
            down_h_[l] = make_gauss_axis_plan(lw, nw, true);
            up_v_[l] = make_gauss_axis_plan(nh, lh, true);
            up_h_[l] = make_gauss_axis_plan(nw, lw, true);
            const double frac = static_cast<double>(l) / static_cast<double>(nlev - 1);
            const double exponent = std::max(0.25, 0.5 * (11.0 - s * (0.5 + 0.5 * frac)));
            curves_[l] = build_gamma_lut(exponent);
            max_diff_[l].assign(static_cast<size_t>(lh * lw), 0.0f);
        }
    }
    if (track_winner_) {
        winner_.assign(static_cast<size_t>(height * width), 0);
    }
}

void OpenFocusCGammaSession::process_frame(const ArrayView& frame, int64_t frame_index, int num_threads) {
    if (frame.shape[0] != height_ || frame.shape[1] != width_) {
        throw std::invalid_argument("OpenFocusCGammaSession frame shape mismatch");
    }
    const int threads = num_threads > 0 ? num_threads : 1;
    const size_t nlev = dims_.size();
    const int64_t stride_acc = channels_ + 1;
    const int64_t row_elems = width_ * channels_;
    const bool packed_input = (frame.ndim == 2 && frame.stride[1] == 1)
        || (frame.ndim == 3 && frame.stride[2] == 1 && frame.stride[1] == channels_);
    const bool direct_u16 = packed_input && frame.itemsize == 2
        && frame.shape[0] == height_ && frame.shape[1] == width_
        && frame.stride[0] == row_elems
        && (channels_ == (frame.ndim == 2 ? 1 : frame.shape[2]));
    std::vector<uint16_t>* buffers[2] = {&cur_raw_, &next_raw_};
    int cur_buf = -1;
    const uint16_t* current_raw = nullptr;
    if (direct_u16) {
        current_raw = reinterpret_cast<const uint16_t*>(frame.data);
    } else {
        cur_raw_.resize(static_cast<size_t>(height_ * width_ * channels_));
        convert_frame_to_u16(frame, cur_raw_.data(), height_, width_, channels_, threads, is_8bit_);
        current_raw = cur_raw_.data();
        cur_buf = 0;
    }
    int next_buf = cur_buf == 0 ? 1 : 0;

    for (size_t l = 0; l + 1 < nlev; ++l) {
        const auto [lh, lw] = dims_[l];
        const auto [nh, nw] = dims_[l + 1];
        std::vector<uint16_t>& down_storage = *buffers[next_buf];
        down_storage.resize(static_cast<size_t>(nh * nw * channels_));
        const uint16_t* down_ptr = down_storage.data();
        gauss_resample_u16(current_raw, lh, lw, channels_, down_storage.data(), nh, nw,
                           down_v_[l], down_h_[l], tmp_vert_, threads);

        const GaussAxisPlan& upv = up_v_[l];
        const GaussAxisPlan& uph = up_h_[l];
        const int32_t vt = upv.max_taps;
        const int32_t ht = uph.max_taps;
        const int32_t* vi = upv.indices.data();
        const float* vw = upv.weights.data();
        const int32_t* hi = uph.indices.data();
        const float* hw = uph.weights.data();
        const int64_t src_row_elems = nw * channels_;

        float* dest = accum_[l].data();
        float* md = max_diff_[l].data();
        const float* lut = curves_[l].data();
        const uint16_t* raw_ptr = current_raw;
        uint16_t* win_ptr = (l == 0 && track_winner_) ? winner_.data() : nullptr;
        const bool first = (frame_index == 0);
        const uint16_t idx16 = static_cast<uint16_t>(frame_index & 0xFFFF);

        parallel_bands(lh, kRowBand, threads, [&](int64_t y0, int64_t y1) {
            const int64_t rows = y1 - y0;
            std::unique_ptr<float[]> vtmp(new float[static_cast<size_t>(rows * src_row_elems)]);
            for (int64_t yy = 0; yy < rows; ++yy) {
                const int64_t y = y0 + yy;
                float* vrow = vtmp.get() + yy * src_row_elems;
                const size_t vbase = static_cast<size_t>(y) * static_cast<size_t>(vt);
                for (int64_t i = 0; i < src_row_elems; ++i) {
                    float acc_f = 0.0f;
                    for (int32_t t = 0; t < vt; ++t) {
                        const uint16_t* r = down_ptr + static_cast<int64_t>(vi[vbase + t]) * src_row_elems;
                        acc_f += static_cast<float>(r[i]) * vw[vbase + t];
                    }
                    vrow[i] = acc_f;
                }
            }
            float srcf[4];
            for (int64_t yy = 0; yy < rows; ++yy) {
                const int64_t y = y0 + yy;
                const float* vrow = vtmp.get() + yy * src_row_elems;
                for (int64_t x = 0; x < lw; ++x) {
                    const int64_t p = y * lw + x;
                    const int64_t pix = p * channels_;
                    const size_t hbase = static_cast<size_t>(x) * static_cast<size_t>(ht);
                    for (int64_t c = 0; c < channels_; ++c) {
                        float up_acc = 0.0f;
                        for (int32_t t = 0; t < ht; ++t) {
                            const int64_t xi = hi[hbase + t];
                            up_acc += vrow[xi * channels_ + c] * hw[hbase + t];
                        }
                        const int64_t idx = pix + c;
                        const float ur = up_acc + 0.5f;
                        const int32_t up_v = ur <= 0.0f ? 0 : (ur >= 65535.0f ? 65535 : static_cast<int32_t>(ur));
                        const int32_t diff_i = (static_cast<int32_t>(raw_ptr[idx]) - up_v) / 2 + 32768;
                        const uint16_t diff_u16 = static_cast<uint16_t>(
                            diff_i < 0 ? 0 : (diff_i > 65535 ? 65535 : diff_i));
                        srcf[c] = static_cast<float>(diff_u16) * kInv65535 - 0.5f;
                    }
                    const float diff_src = (channels_ >= 3)
                        ? (std::fabs(srcf[0]) + std::fabs(srcf[1]) + std::fabs(srcf[2])) * kThird
                        : std::fabs(srcf[0]);
                    float* dpx = dest + p * stride_acc;
                    if (first) {
                        for (int64_t c = 0; c < channels_; ++c) dpx[c] = srcf[c];
                        dpx[channels_] = 1.0f;
                        md[p] = diff_src;
                        if (win_ptr) win_ptr[p] = idx16;
                    } else {
                        const float cur_md = md[p];
                        if (diff_src > cur_md) {
                            const float denom = diff_src > 1e-5f ? diff_src : 1e-5f;
                            const float w = interp_lut(lut, cur_md / denom);
                            for (int64_t c = 0; c < channels_; ++c) {
                                dpx[c] = dpx[c] * w + srcf[c];
                            }
                            dpx[channels_] = dpx[channels_] * w + 1.0f;
                            md[p] = diff_src;
                            if (win_ptr) win_ptr[p] = idx16;
                        } else {
                            const float denom = cur_md > 1e-5f ? cur_md : 1e-5f;
                            const float w = interp_lut(lut, diff_src / denom);
                            for (int64_t c = 0; c < channels_; ++c) {
                                dpx[c] += srcf[c] * w;
                            }
                            dpx[channels_] += w;
                        }
                    }
                }
            }
        });
        const int old_buf = cur_buf;
        cur_buf = next_buf;
        current_raw = down_ptr;
        next_buf = old_buf >= 0 ? old_buf : (next_buf == 0 ? 1 : 0);
    }

    // Coarsest level: online running mean across all frames.
    const size_t top = nlev - 1;
    const auto [th, tw] = dims_[top];
    float* top_dest = accum_[top].data();
    const uint16_t* top_raw = current_raw;
    const float w_old = static_cast<float>(frame_index);
    const float inv_n = 1.0f / static_cast<float>(frame_index + 1);
    parallel_bands(th, kRowBand, threads, [&](int64_t y0, int64_t y1) {
        for (int64_t y = y0; y < y1; ++y) {
            for (int64_t x = 0; x < tw; ++x) {
                const int64_t p = y * tw + x;
                float* dpx = top_dest + p * stride_acc;
                for (int64_t c = 0; c < channels_; ++c) {
                    const float v = static_cast<float>(top_raw[p * channels_ + c]) * kInv65535;
                    dpx[c] = (frame_index == 0) ? v : ((dpx[c] * w_old + v) * inv_n);
                }
                dpx[channels_] = 1.0f;
            }
        }
    });
}

void OpenFocusCGammaSession::finalize(const ArrayView& out, bool is_u8, int num_threads) {
    const int threads = num_threads > 0 ? num_threads : 1;
    const size_t nlev = dims_.size();
    const int64_t stride_acc = channels_ + 1;
    for (int l = static_cast<int>(nlev) - 2; l >= 0; --l) {
        const auto [lh, lw] = dims_[static_cast<size_t>(l)];
        const auto [nh, nw] = dims_[static_cast<size_t>(l + 1)];
        const GaussAxisPlan& upv = up_v_[static_cast<size_t>(l)];
        const GaussAxisPlan& uph = up_h_[static_cast<size_t>(l)];
        const int32_t vt = upv.max_taps;
        const int32_t ht = uph.max_taps;
        const int32_t* vi = upv.indices.data();
        const float* vw = upv.weights.data();
        const int32_t* hi = uph.indices.data();
        const float* hw = uph.weights.data();
        const float* src = accum_[static_cast<size_t>(l + 1)].data();
        float* dest = accum_[static_cast<size_t>(l)].data();
        const int64_t src_row_elems = nw * stride_acc;
        const int64_t row_elems = lw * stride_acc;
        parallel_bands(lh, kRowBand, threads, [&](int64_t y0, int64_t y1) {
            const int64_t rows = y1 - y0;
            std::unique_ptr<float[]> vtmp(new float[static_cast<size_t>(rows * src_row_elems)]);
            std::unique_ptr<float[]> bg(new float[static_cast<size_t>(rows * row_elems)]);
            for (int64_t yy = 0; yy < rows; ++yy) {
                const int64_t y = y0 + yy;
                float* vrow = vtmp.get() + yy * src_row_elems;
                const size_t vbase = static_cast<size_t>(y) * static_cast<size_t>(vt);
                for (int64_t i = 0; i < src_row_elems; ++i) {
                    float acc_f = 0.0f;
                    for (int32_t t = 0; t < vt; ++t) {
                        const float* r = src + static_cast<int64_t>(vi[vbase + t]) * src_row_elems;
                        acc_f += r[i] * vw[vbase + t];
                    }
                    vrow[i] = acc_f;
                }
                float* brow = bg.get() + yy * row_elems;
                for (int64_t x = 0; x < lw; ++x) {
                    const size_t hbase = static_cast<size_t>(x) * static_cast<size_t>(ht);
                    for (int64_t c = 0; c < channels_; ++c) {
                        float acc_f = 0.0f;
                        for (int32_t t = 0; t < ht; ++t) {
                            const int64_t xi = hi[hbase + t];
                            acc_f += vrow[xi * stride_acc + c] * hw[hbase + t];
                        }
                        brow[x * stride_acc + c] = acc_f;
                    }
                }
            }
            for (int64_t yy = 0; yy < rows; ++yy) {
                const int64_t y = y0 + yy;
                const float* brow = bg.get() + yy * row_elems;
                for (int64_t x = 0; x < lw; ++x) {
                    const int64_t p = (y * lw + x) * stride_acc;
                    const int64_t b = x * stride_acc;
                    const float alpha = dest[p + channels_] > 1e-12f ? dest[p + channels_] : 1e-12f;
                    const float factor = 2.0f / alpha;
                    for (int64_t c = 0; c < channels_; ++c) {
                        const float bg_v = std::clamp(brow[b + c], 0.0f, 1.0f);
                        float v = dest[p + c] * factor + bg_v;
                        if (v < 0.0f) v = 0.0f;
                        else if (v > 1.0f) v = 1.0f;
                        dest[p + c] = v;
                    }
                    dest[p + channels_] = 1.0f;
                }
            }
        });
    }

    const float* fin = accum_[0].data();
    parallel_bands(height_, kRowBand, threads, [&](int64_t y0, int64_t y1) {
        for (int64_t y = y0; y < y1; ++y) {
            for (int64_t x = 0; x < width_; ++x) {
                const int64_t sp = (y * width_ + x) * stride_acc;
                for (int64_t c = 0; c < channels_; ++c) {
                    const int64_t doff = y * out.stride[0] + x * out.stride[1]
                            + (out.ndim == 3 ? c * out.stride[2] : 0);
                    if (is_u8) {
                        const float v = fin[sp + c];
                        static_cast<uint8_t*>(out.data)[doff] = static_cast<uint8_t>(
                            static_cast<uint16_t>(std::clamp(v * 65535.0f + 0.5f, 0.0f, 65535.0f)) >> 8);
                    } else {
                        const float scaled = fin[sp + c] * 255.0f;
                        static_cast<float*>(out.data)[doff] = fminf(fmaxf(scaled, 0.0f), 255.0f);
                    }
                }
            }
        }
    });
}

void OpenFocusCGammaSession::release() {
    accum_.clear(); accum_.shrink_to_fit();
    max_diff_.clear(); max_diff_.shrink_to_fit();
    winner_.clear(); winner_.shrink_to_fit();
    cur_raw_.clear(); cur_raw_.shrink_to_fit();
    next_raw_.clear(); next_raw_.shrink_to_fit();
    tmp_vert_.clear(); tmp_vert_.shrink_to_fit();
}

OpenFocusBPyramidSession::OpenFocusBPyramidSession(
    int64_t height, int64_t width, int64_t channels,
    const uint16_t* depth, int64_t frame_count, int num_threads, bool is_8bit
) : height_(height), width_(width), channels_(channels),
    frame_count_(frame_count), step_(0), is_8bit_(is_8bit) {
    if (height <= 0 || width <= 0 || frame_count < 2 || depth == nullptr
            || (channels != 1 && channels != 3 && channels != 4)) {
        throw std::invalid_argument("OpenFocusBPyramidSession invalid arguments");
    }
    step_ = 65535 / std::max<int64_t>(1, frame_count - 1);
    dims_ = gauss_pyramid_dims(height, width, 128);
    const size_t nlev = dims_.size();
    down_v_.resize(nlev > 0 ? nlev - 1 : 0);
    down_h_.resize(nlev > 0 ? nlev - 1 : 0);
    up_v_.resize(nlev > 0 ? nlev - 1 : 0);
    up_h_.resize(nlev > 0 ? nlev - 1 : 0);
    depth_pyr_.resize(nlev);
    merged_.resize(nlev);

    const int threads = num_threads > 0 ? num_threads : 1;
    depth_pyr_[0].assign(depth, depth + height * width);
    merged_[0].assign(static_cast<size_t>(height * width * channels), 0);
    for (size_t l = 0; l + 1 < nlev; ++l) {
        const auto [lh, lw] = dims_[l];
        const auto [nh, nw] = dims_[l + 1];
        down_v_[l] = make_gauss_axis_plan(lh, nh, false);
        down_h_[l] = make_gauss_axis_plan(lw, nw, false);
        up_v_[l] = make_gauss_axis_plan(nh, lh, false);
        up_h_[l] = make_gauss_axis_plan(nw, lw, false);
        depth_pyr_[l + 1].resize(static_cast<size_t>(nh * nw));
        const GaussAxisPlan depth_down_v = make_bilinear_axis_plan(lh, nh);
        const GaussAxisPlan depth_down_h = make_bilinear_axis_plan(lw, nw);
        gauss_resample_u16(depth_pyr_[l].data(), lh, lw, 1, depth_pyr_[l + 1].data(), nh, nw,
                           depth_down_v, depth_down_h, tmp_vert_, threads);
        merged_[l + 1].assign(static_cast<size_t>(nh * nw * channels), 0);
    }
}

void OpenFocusBPyramidSession::merge_frame(const ArrayView& frame, int64_t frame_index, int num_threads) {
    if (frame.shape[0] != height_ || frame.shape[1] != width_) {
        throw std::invalid_argument("OpenFocusBPyramidSession frame shape mismatch");
    }
    const int threads = num_threads > 0 ? num_threads : 1;
    const size_t nlev = dims_.size();
    cur_raw_.resize(static_cast<size_t>(height_ * width_ * channels_));
    convert_frame_to_u16(frame, cur_raw_.data(), height_, width_, channels_, threads, is_8bit_);

    for (size_t l = 0; l + 1 < nlev; ++l) {
        const auto [lh, lw] = dims_[l];
        const auto [nh, nw] = dims_[l + 1];
        const int64_t row_e = lw * channels_;
        const int64_t src_row_elems = nw * channels_;
        next_raw_.resize(static_cast<size_t>(nh * nw * channels_));
        gauss_resample_u16(cur_raw_.data(), lh, lw, channels_, next_raw_.data(), nh, nw,
                           down_v_[l], down_h_[l], tmp_vert_, threads);
        const GaussAxisPlan& upv = up_v_[l];
        const GaussAxisPlan& uph = up_h_[l];
        const int32_t vt = upv.max_taps;
        const int32_t ht = uph.max_taps;
        const int32_t* vi = upv.indices.data();
        const float* vw = upv.weights.data();
        const int32_t* hi = uph.indices.data();
        const float* hw = uph.weights.data();
        const uint16_t* cur_ptr = cur_raw_.data();
        const uint16_t* down_ptr = next_raw_.data();
        const uint16_t* depth_ptr = depth_pyr_[l].data();
        uint16_t* acc = merged_[l].data();
        const int32_t base = static_cast<int32_t>(step_ * frame_index);
        const int32_t step32 = static_cast<int32_t>(step_);
        const int32_t neg_step = -step32;
        parallel_bands(lh, kRowBand, threads, [&](int64_t y0, int64_t y1) {
            const int64_t rows = y1 - y0;
            std::unique_ptr<float[]> vtmp(new float[static_cast<size_t>(rows * src_row_elems)]);
            std::unique_ptr<uint16_t[]> detail(new uint16_t[static_cast<size_t>(rows * row_e)]);
            for (int64_t yy = 0; yy < rows; ++yy) {
                const int64_t y = y0 + yy;
                float* vrow = vtmp.get() + yy * src_row_elems;
                const size_t vbase = static_cast<size_t>(y) * static_cast<size_t>(vt);
                for (int64_t i = 0; i < src_row_elems; ++i) {
                    float acc_f = 0.0f;
                    for (int32_t t = 0; t < vt; ++t) {
                        const uint16_t* r = down_ptr + static_cast<int64_t>(vi[vbase + t]) * src_row_elems;
                        acc_f += static_cast<float>(r[i]) * vw[vbase + t];
                    }
                    vrow[i] = acc_f;
                }
                const uint16_t* cur_row = cur_ptr + y * row_e;
                uint16_t* drow = detail.get() + yy * row_e;
                for (int64_t x = 0; x < lw; ++x) {
                    const size_t hbase = static_cast<size_t>(x) * static_cast<size_t>(ht);
                    for (int64_t c = 0; c < channels_; ++c) {
                        float acc_f = 0.0f;
                        for (int32_t t = 0; t < ht; ++t) {
                            const int64_t xi = hi[hbase + t];
                            acc_f += vrow[xi * channels_ + c] * hw[hbase + t];
                        }
                        const float ur = acc_f + 0.5f;
                        const int32_t up_v = ur <= 0.0f ? 0 : (ur >= 65535.0f ? 65535 : static_cast<int32_t>(ur));
                        const int64_t off = x * channels_ + c;
                        const int32_t diff_i = (static_cast<int32_t>(cur_row[off]) - up_v) / 2 + 32768;
                        drow[off] = static_cast<uint16_t>(
                            diff_i < 0 ? 0 : (diff_i > 65535 ? 65535 : diff_i));
                    }
                }
            }
            uint16_t* acc_band = acc + y0 * row_e;
            const uint16_t* depth_band = depth_ptr + y0 * lw;
            if (frame_index == 0) {
                std::memcpy(acc_band, detail.get(), static_cast<size_t>(rows * row_e) * sizeof(uint16_t));
            } else {
                for (int64_t yy = 0; yy < rows; ++yy) {
                    merge_level_row_u16(acc_band + yy * row_e, detail.get() + yy * row_e,
                                        depth_band + yy * lw, lw, channels_, base, step32, neg_step);
                }
            }
        });
        cur_raw_.swap(next_raw_);
    }
    const size_t top = nlev - 1;
    const auto [th, tw] = dims_[top];
    merge_level_band_u16(merged_[top].data(), cur_raw_.data(), depth_pyr_[top].data(),
                         th, tw, channels_, frame_index, step_, threads);
}

void OpenFocusBPyramidSession::finalize(const ArrayView& out, bool is_u8, int num_threads) {
    const int threads = num_threads > 0 ? num_threads : 1;
    const size_t nlev = dims_.size();
    for (int l = static_cast<int>(nlev) - 2; l >= 0; --l) {
        const auto [lh, lw] = dims_[static_cast<size_t>(l)];
        const auto [nh, nw] = dims_[static_cast<size_t>(l + 1)];
        const GaussAxisPlan& upv = up_v_[static_cast<size_t>(l)];
        const GaussAxisPlan& uph = up_h_[static_cast<size_t>(l)];
        const int32_t vt = upv.max_taps;
        const int32_t ht = uph.max_taps;
        const int32_t* vi = upv.indices.data();
        const float* vw = upv.weights.data();
        const int32_t* hi = uph.indices.data();
        const float* hw = uph.weights.data();
        const uint16_t* src = merged_[static_cast<size_t>(l + 1)].data();
        uint16_t* dst = merged_[static_cast<size_t>(l)].data();
        const int64_t row_e = lw * channels_;
        const int64_t src_row_elems = nw * channels_;
        parallel_bands(lh, kRowBand, threads, [&](int64_t y0, int64_t y1) {
            const int64_t rows = y1 - y0;
            std::unique_ptr<float[]> vtmp(new float[static_cast<size_t>(rows * src_row_elems)]);
            std::unique_ptr<uint16_t[]> bg(new uint16_t[static_cast<size_t>(rows * row_e)]);
            for (int64_t yy = 0; yy < rows; ++yy) {
                const int64_t y = y0 + yy;
                float* vrow = vtmp.get() + yy * src_row_elems;
                const size_t vbase = static_cast<size_t>(y) * static_cast<size_t>(vt);
                for (int64_t i = 0; i < src_row_elems; ++i) {
                    float acc_f = 0.0f;
                    for (int32_t t = 0; t < vt; ++t) {
                        const uint16_t* r = src + static_cast<int64_t>(vi[vbase + t]) * src_row_elems;
                        acc_f += static_cast<float>(r[i]) * vw[vbase + t];
                    }
                    vrow[i] = acc_f;
                }
                uint16_t* brow = bg.get() + yy * row_e;
                for (int64_t x = 0; x < lw; ++x) {
                    const size_t hbase = static_cast<size_t>(x) * static_cast<size_t>(ht);
                    for (int64_t c = 0; c < channels_; ++c) {
                        float acc_f = 0.0f;
                        for (int32_t t = 0; t < ht; ++t) {
                            const int64_t xi = hi[hbase + t];
                            acc_f += vrow[xi * channels_ + c] * hw[hbase + t];
                        }
                        brow[x * channels_ + c] = f32_to_u16_round(acc_f);
                    }
                }
            }
            for (int64_t yy = 0; yy < rows; ++yy) {
                uint16_t* drow = dst + (y0 + yy) * row_e;
                const uint16_t* brow = bg.get() + yy * row_e;
                for (int64_t i = 0; i < row_e; ++i) {
                    int32_t v = (static_cast<int32_t>(drow[i]) - 32768) * 2 + static_cast<int32_t>(brow[i]);
                    if (v < 0) v = 0;
                    else if (v > 65535) v = 65535;
                    drow[i] = static_cast<uint16_t>(v);
                }
            }
        });
    }

    const uint16_t* fin = merged_[0].data();
    constexpr float kScaleTo255 = 255.0f / 65535.0f;
    parallel_bands(height_, kRowBand, threads, [&](int64_t y0, int64_t y1) {
        for (int64_t y = y0; y < y1; ++y) {
            for (int64_t x = 0; x < width_; ++x) {
                const int64_t sp = (y * width_ + x) * channels_;
                for (int64_t c = 0; c < channels_; ++c) {
                    const uint16_t val_u16 = fin[sp + c];
                    const int64_t doff = y * out.stride[0] + x * out.stride[1]
                            + (out.ndim == 3 ? c * out.stride[2] : 0);
                    if (is_u8) {
                        static_cast<uint8_t*>(out.data)[doff] = static_cast<uint8_t>(val_u16 >> 8);
                    } else {
                        const float scaled = static_cast<float>(val_u16) * kScaleTo255;
                        static_cast<float*>(out.data)[doff] = fminf(fmaxf(scaled, 0.0f), 255.0f);
                    }
                }
            }
        }
    });
}

void OpenFocusBPyramidSession::release() {
    depth_pyr_.clear(); depth_pyr_.shrink_to_fit();
    merged_.clear(); merged_.shrink_to_fit();
    cur_raw_.clear(); cur_raw_.shrink_to_fit();
    next_raw_.clear(); next_raw_.shrink_to_fit();
    up_raw_.clear(); up_raw_.shrink_to_fit();
    detail_buf_.clear(); detail_buf_.shrink_to_fit();
    up_f32_.clear(); up_f32_.shrink_to_fit();
    tmp_vert_.clear(); tmp_vert_.shrink_to_fit();
}

}  // namespace openfocus
