#pragma once

#include <cstdint>

namespace openfocus::lp {

// Element-strided view of up to a 4-D array. openfocus::ArrayView stops at
// three dimensions, which the (M, H, W, 3) stacks here do not fit.
struct LpView {
    void* data = nullptr;
    int64_t shape[4]{1, 1, 1, 1};
    int64_t stride[4]{1, 1, 1, 1};
    int ndim = 2;
    int itemsize = 1;
    bool is_signed = false;
    bool is_float = false;
};

void update_max(const LpView& cur, const LpView& best, const LpView& win, int64_t idx);

void merge_max(const LpView& src_v, const LpView& src_i, const LpView& dst_v, const LpView& dst_i);

void argmax_u8_chunk(const LpView& w_sub, int64_t c_s, int64_t c_e,
                     const LpView& best_out, const LpView& win_out);

void gather_indexed_band(const LpView& stack, const LpView& indices, const LpView& out,
                         int64_t rs, int64_t re);

void gather_continuous_band(const LpView& stack, const LpView& depth, const LpView& out,
                            int64_t rs, int64_t re);

void gather_normalized_detail_band(const LpView& fine, const LpView& coarse, const LpView& winner,
                                   const LpView& x0, const LpView& x1, const LpView& fx,
                                   const LpView& y0, const LpView& y1, const LpView& fy,
                                   const LpView& out, int64_t rs, int64_t re);

// Weber-normalized Laplacian detail |g - e| / (max(g, e) + 12) * 255,
// rounded half-to-even and clipped to uint8. Integer inputs are always finite,
// so the native path mirrors the NumPy float32 operation order exactly.
void weber_response(const LpView& gray, const LpView& expected, const LpView& out);

// Half-resolution 2x2 Weber detail energy from uint8 gray:
// mean of the four samples, mean of |v - mean| / (max(v, mean) + 25.5),
// both float32 in the reference reduction order. The 5x5 blur stays in Python.
void detail_energy_half(const LpView& gray, const LpView& out);

// Per-pixel strict top-two detail scan over a (M, H, W) uint16 stack, matching
// core/live_preview.py::_b_detail_top2 bit for bit. Ties keep the earlier
// index for best/winner while still allowing second to equal best.
void detail_top2_u16(const LpView& d_sub, const LpView& det_best, const LpView& det_second,
                     const LpView& det_winner, int num_threads = 0);

// Raw-develop preview gamma/toe conversion: float32 RGB [0, 1] (H, W, 3) to
// uint8 BGR (H, W, 3), matching core/raw_develop.py::_render_from_linear_entry.
void raw_preview_gamma_bgr(const LpView& src_rgb, const LpView& dst_bgr,
                           float inv_gamma, float toe_slope, int num_threads = 0);

// Weber contrast between two float32 planes: |g - f| / (max(g, f) + 25.5).
void weber_contrast_f32(const LpView& gray, const LpView& fine, const LpView& out_diff,
                        int num_threads = 0);

// Activity accumulation: sum_act += act and strict-greater max tracking into
// best_act/best_idx (int16 frame index).
void accumulate_max_f32(const LpView& act, const LpView& sum_act, const LpView& best_act,
                        const LpView& best_idx, int16_t frame_idx, int num_threads = 0);

// Fused pyramid detail weight from contiguous uint8 BGR fine/up planes:
// clamp(sqrt(|fine-up|_1 / ((up.b+up.g+up.r)/3 + 25.5)) * 255/sqrt(3), 0, 255)
// truncated to uint8, then zeroing the first/last rows and columns when > 2.
void pyramid_weight_u8(const LpView& fine_u8, const LpView& up_u8, const LpView& out_w_u8,
                       int num_threads = 0);

}  // namespace openfocus::lp