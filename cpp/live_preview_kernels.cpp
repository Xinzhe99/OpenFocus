// Real-time color live-preview CPU kernels ported from core/live_preview.py.
// Every kernel mirrors its ``_nb_*`` reference predecessor bit for bit: the
// strict-greater comparisons in the max trackers, the index clamps and the
// fixed-point blend in the indexed gather, the exact ``int((d - i0) * 256.0
// + 0.5)`` fixed point in the continuous gather, and the float32 operation
// order in the normalized-detail kernel (multiply and add stay separately
// rounded), so preview parity holds across the native and reference dispatch
// tiers. The Python module keeps allocation at its edge; this translation
// unit only reads inputs and writes caller-provided buffers.

#include "live_preview_kernels.hpp"

#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>

#include <cstdint>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>

// Keep multiply and add separately rounded like the reference kernels;
// harmless where the build already passes -ffp-contract=off / /fp:strict.
#pragma STDC FP_CONTRACT OFF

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

namespace {

// Accepted dtypes, keyed off the view flags the binding layer fills.
enum LpKind : int { kUnknown = -1, kU8 = 0, kU16 = 1, kI16 = 2, kI32 = 3, kF32 = 4 };

LpKind kind_of(const LpView& v) {
    if (v.is_float) {
        return v.itemsize == 4 ? kF32 : kUnknown;
    }
    if (v.is_signed) {
        return v.itemsize == 2 ? kI16 : (v.itemsize == 4 ? kI32 : kUnknown);
    }
    return v.itemsize == 1 ? kU8 : (v.itemsize == 2 ? kU16 : kUnknown);
}

// Calls fn with the C++ type standing for the view's dtype kind. Callers
// validate first, so kUnknown never reaches the switch.
template <typename Fn>
inline void visit_kind(LpKind k, Fn&& fn) {
    switch (k) {
        case kU8: fn(std::uint8_t{}); break;
        case kU16: fn(std::uint16_t{}); break;
        case kI16: fn(std::int16_t{}); break;
        case kI32: fn(std::int32_t{}); break;
        default: fn(float{}); break;
    }
}

template <LpKind... Ks>
void require_kind(const LpView& v, const char* what) {
    const LpKind k = kind_of(v);
    if (((k == Ks) || ...)) {
        return;
    }
    throw std::invalid_argument(std::string(what) + " has an unsupported dtype");
}

void require_same_kind(const LpView& v, const LpView& other, const char* what) {
    if (kind_of(v) != kind_of(other)) {
        throw std::invalid_argument(std::string(what) + " must match the value dtype");
    }
}

void require_ndim(const LpView& v, int ndim, const char* what) {
    if (v.ndim != ndim) {
        throw std::invalid_argument(std::string(what) + " must be " + std::to_string(ndim) + "-D");
    }
}

// --------------------------------------------------------------------------
// of_lp_update_max: one strict-greater max track over 2-D planes.
// --------------------------------------------------------------------------

template <typename V, typename W>
void update_max_typed(const LpView& cur, const LpView& best, const LpView& win, int64_t idx) {
    const int64_t h = cur.shape[0], w = cur.shape[1];
    for (int64_t y = 0; y < h; ++y) {
        const V* crow = static_cast<const V*>(cur.data) + y * cur.stride[0];
        V* brow = static_cast<V*>(best.data) + y * best.stride[0];
        W* wrow = static_cast<W*>(win.data) + y * win.stride[0];
        for (int64_t x = 0; x < w; ++x) {
            const V value = crow[x * cur.stride[1]];
            if (value > brow[x * best.stride[1]]) {
                brow[x * best.stride[1]] = value;
                wrow[x * win.stride[1]] = static_cast<W>(idx);
            }
        }
    }
}

void update_max(const LpView& cur, const LpView& best, const LpView& win, int64_t idx) {
    require_ndim(cur, 2, "cur");
    require_ndim(best, 2, "best");
    require_ndim(win, 2, "win");
    require_kind<kU8, kU16, kF32>(cur, "cur");
    require_same_kind(best, cur, "best");
    require_kind<kI16, kI32>(win, "win");
    const LpKind kv = kind_of(cur), kw = kind_of(win);
    visit_kind(kv, [&](auto tag_v) {
        visit_kind(kw, [&](auto tag_w) {
            update_max_typed<std::decay_t<decltype(tag_v)>, std::decay_t<decltype(tag_w)>>(cur, best, win, idx);
        });
    });
}

// --------------------------------------------------------------------------
// of_lp_merge_max: fold one chunk's (value, index) planes into the running max.
// --------------------------------------------------------------------------

template <typename V, typename I>
void merge_max_typed(const LpView& src_v, const LpView& src_i, const LpView& dst_v, const LpView& dst_i) {
    const int64_t h = src_v.shape[0], w = src_v.shape[1];
    for (int64_t y = 0; y < h; ++y) {
        const V* svrow = static_cast<const V*>(src_v.data) + y * src_v.stride[0];
        const I* sirow = static_cast<const I*>(src_i.data) + y * src_i.stride[0];
        V* dvrow = static_cast<V*>(dst_v.data) + y * dst_v.stride[0];
        I* dirow = static_cast<I*>(dst_i.data) + y * dst_i.stride[0];
        for (int64_t x = 0; x < w; ++x) {
            const V value = svrow[x * src_v.stride[1]];
            if (value > dvrow[x * dst_v.stride[1]]) {
                dvrow[x * dst_v.stride[1]] = value;
                dirow[x * dst_i.stride[1]] = sirow[x * src_i.stride[1]];
            }
        }
    }
}

void merge_max(const LpView& src_v, const LpView& src_i, const LpView& dst_v, const LpView& dst_i) {
    require_ndim(src_v, 2, "src_v");
    require_ndim(src_i, 2, "src_i");
    require_ndim(dst_v, 2, "dst_v");
    require_ndim(dst_i, 2, "dst_i");
    require_kind<kU8, kU16, kF32>(src_v, "src_v");
    require_same_kind(dst_v, src_v, "dst_v");
    require_kind<kI16, kI32>(src_i, "src_i");
    require_same_kind(dst_i, src_i, "src_i");
    const LpKind kv = kind_of(src_v), ki = kind_of(src_i);
    visit_kind(kv, [&](auto tag_v) {
        visit_kind(ki, [&](auto tag_i) {
            merge_max_typed<std::decay_t<decltype(tag_v)>, std::decay_t<decltype(tag_i)>>(src_v, src_i, dst_v, dst_i);
        });
    });
}

// --------------------------------------------------------------------------
// of_lp_argmax_u8_chunk: strict argmax over a uint8 (M, H, W) chunk.
// --------------------------------------------------------------------------

void argmax_u8_chunk(const LpView& w_sub, int64_t c_s, int64_t c_e,
                     const LpView& best_out, const LpView& win_out) {
    require_ndim(w_sub, 3, "w_sub");
    require_ndim(best_out, 2, "best_out");
    require_ndim(win_out, 2, "win_out");
    require_kind<kU8>(w_sub, "w_sub");
    require_kind<kU8>(best_out, "best_out");
    require_kind<kI16>(win_out, "win_out");
    const int64_t lh = w_sub.shape[1], lw = w_sub.shape[2];
    // best starts as a copy of plane c_s and win stays filled with c_s, then
    // planes c_s + 1 .. c_e - 1 run the strict-greater update, like the
    // reference ``w_sub[c_s].copy()`` / ``np.full(..., c_s)`` seeding.
    for (int64_t y = 0; y < lh; ++y) {
        const std::uint8_t* srow = static_cast<const std::uint8_t*>(w_sub.data)
                + c_s * w_sub.stride[0] + y * w_sub.stride[1];
        std::uint8_t* brow = static_cast<std::uint8_t*>(best_out.data) + y * best_out.stride[0];
        std::int16_t* wrow = static_cast<std::int16_t*>(win_out.data) + y * win_out.stride[0];
        for (int64_t x = 0; x < lw; ++x) {
            brow[x * best_out.stride[1]] = srow[x * w_sub.stride[2]];
            wrow[x * win_out.stride[1]] = static_cast<std::int16_t>(c_s);
        }
    }
    for (int64_t i = c_s + 1; i < c_e; ++i) {
        for (int64_t y = 0; y < lh; ++y) {
            const std::uint8_t* srow = static_cast<const std::uint8_t*>(w_sub.data)
                    + i * w_sub.stride[0] + y * w_sub.stride[1];
            std::uint8_t* brow = static_cast<std::uint8_t*>(best_out.data) + y * best_out.stride[0];
            std::int16_t* wrow = static_cast<std::int16_t*>(win_out.data) + y * win_out.stride[0];
            for (int64_t x = 0; x < lw; ++x) {
                const std::uint8_t value = srow[x * w_sub.stride[2]];
                if (value > brow[x * best_out.stride[1]]) {
                    brow[x * best_out.stride[1]] = value;
                    wrow[x * win_out.stride[1]] = static_cast<std::int16_t>(i);
                }
            }
        }
    }
}

// --------------------------------------------------------------------------
// of_lp_gather_indexed_band: clamped per-pixel gather from a (M, H, W, 3) stack.
// --------------------------------------------------------------------------

template <typename I>
void gather_indexed_typed(const LpView& stack, const LpView& indices, const LpView& out,
                          int64_t rs, int64_t re) {
    const int64_t m = stack.shape[0], w = stack.shape[2], last = m - 1;
    for (int64_t y = rs; y < re; ++y) {
        const I* irow = static_cast<const I*>(indices.data) + y * indices.stride[0];
        std::uint8_t* orow = static_cast<std::uint8_t*>(out.data) + y * out.stride[0];
        for (int64_t x = 0; x < w; ++x) {
            int64_t idx = static_cast<int64_t>(irow[x * indices.stride[1]]);
            idx = idx < 0 ? 0 : (idx > last ? last : idx);
            const std::uint8_t* spix = static_cast<const std::uint8_t*>(stack.data)
                    + idx * stack.stride[0] + y * stack.stride[1] + x * stack.stride[2];
            std::uint8_t* optr = orow + x * out.stride[1];
            for (int64_t c = 0; c < 3; ++c) {
                optr[c * out.stride[2]] = spix[c * stack.stride[3]];
            }
        }
    }
}

void gather_indexed_band(const LpView& stack, const LpView& indices, const LpView& out,
                         int64_t rs, int64_t re) {
    require_ndim(stack, 4, "stack_bgr");
    require_ndim(indices, 2, "indices");
    require_ndim(out, 3, "out");
    require_kind<kU8>(stack, "stack_bgr");
    require_kind<kU8, kU16, kI16, kI32>(indices, "indices");
    require_kind<kU8>(out, "out");
    const LpKind ki = kind_of(indices);
    visit_kind(ki, [&](auto tag) {
        gather_indexed_typed<std::decay_t<decltype(tag)>>(stack, indices, out, rs, re);
    });
}

// --------------------------------------------------------------------------
// of_lp_gather_continuous_band: fixed-point linear blend between stack planes.
// --------------------------------------------------------------------------

void gather_continuous_band(const LpView& stack, const LpView& depth, const LpView& out,
                            int64_t rs, int64_t re) {
    require_ndim(stack, 4, "stack_bgr");
    require_ndim(depth, 2, "depth");
    require_ndim(out, 3, "out");
    require_kind<kU8>(stack, "stack_bgr");
    require_kind<kF32>(depth, "depth");
    require_kind<kU8>(out, "out");
    const int64_t m = stack.shape[0], w = stack.shape[2];
    const float max_f = static_cast<float>(m - 1);
    for (int64_t y = rs; y < re; ++y) {
        const float* drow = static_cast<const float*>(depth.data) + y * depth.stride[0];
        std::uint8_t* orow = static_cast<std::uint8_t*>(out.data) + y * out.stride[0];
        for (int64_t x = 0; x < w; ++x) {
            const float d = drow[x * depth.stride[1]];
            int64_t i0 = 0, i1 = 0;
            int w1 = 0;
            if (d <= 0.0f) {
                i0 = i1 = 0;
                w1 = 0;
            } else if (d >= max_f) {
                i0 = i1 = m - 1;
                w1 = 0;
            } else {
                i0 = static_cast<int64_t>(d);
                i1 = i0 + 1;
                // Exactly the reference ``int((d - i0) * 256.0 + 0.5)``:
                // numba promotes the float32 depth minus the integer index to
                // float64, and every intermediate (the exact difference, the
                // power-of-two product, and the +0.5 for any value whose
                // truncation is >= 1) stays exact in float64, so the double
                // evaluation is the faithful one.
                w1 = static_cast<int>((static_cast<double>(d) - static_cast<double>(i0)) * 256.0 + 0.5);
            }
            const int w0 = 256 - w1;
            const std::uint8_t* s0 = static_cast<const std::uint8_t*>(stack.data)
                    + i0 * stack.stride[0] + y * stack.stride[1] + x * stack.stride[2];
            const std::uint8_t* s1 = static_cast<const std::uint8_t*>(stack.data)
                    + i1 * stack.stride[0] + y * stack.stride[1] + x * stack.stride[2];
            std::uint8_t* optr = orow + x * out.stride[1];
            for (int64_t c = 0; c < 3; ++c) {
                optr[c * out.stride[2]] = static_cast<std::uint8_t>(
                        (static_cast<int>(s0[c * stack.stride[3]]) * w0
                         + static_cast<int>(s1[c * stack.stride[3]]) * w1 + 128) >> 8);
            }
        }
    }
}

// --------------------------------------------------------------------------
// of_lp_gather_normalized_detail_band: bilinear coarse upsampling and the
// (fine - up) / (up + 0.1) normalized detail, in reference float32 order.
// --------------------------------------------------------------------------

template <typename F, typename C, typename W>
void gather_normalized_detail_typed(const LpView& fine, const LpView& coarse, const LpView& winner,
                                    const LpView& x0, const LpView& x1, const LpView& fx,
                                    const LpView& y0, const LpView& y1, const LpView& fy,
                                    const LpView& out, int64_t rs, int64_t re) {
    const int64_t m = coarse.shape[0], tw = fine.shape[2];
    // np.float32(1.0 / 255.0) and np.float32(0.1), the reference constants.
    const float inv255 = static_cast<float>(1.0 / 255.0);
    const float eps01 = static_cast<float>(0.1);
    for (int64_t y = rs; y < re; ++y) {
        const int64_t ry0 = static_cast<const int32_t*>(y0.data)[y * y0.stride[0]];
        const int64_t ry1 = static_cast<const int32_t*>(y1.data)[y * y1.stride[0]];
        const float fyv = static_cast<const float*>(fy.data)[y * fy.stride[0]];
        const float gy = 1.0f - fyv;
        const W* wrow = static_cast<const W*>(winner.data) + y * winner.stride[0];
        float* orow = static_cast<float*>(out.data) + y * out.stride[0];
        for (int64_t x = 0; x < tw; ++x) {
            int64_t idx = static_cast<int64_t>(wrow[x * winner.stride[1]]);
            idx = idx < 0 ? 0 : (idx > m - 1 ? m - 1 : idx);
            const int64_t cx0 = static_cast<const int32_t*>(x0.data)[x * x0.stride[0]];
            const int64_t cx1 = static_cast<const int32_t*>(x1.data)[x * x1.stride[0]];
            const float fxv = static_cast<const float*>(fx.data)[x * fx.stride[0]];
            const float gx = 1.0f - fxv;
            const float w00 = gy * gx, w01 = gy * fxv, w10 = fyv * gx, w11 = fyv * fxv;
            const C* cbase = static_cast<const C*>(coarse.data) + idx * coarse.stride[0];
            const C* c00 = cbase + ry0 * coarse.stride[1] + cx0 * coarse.stride[2];
            const C* c01 = cbase + ry0 * coarse.stride[1] + cx1 * coarse.stride[2];
            const C* c10 = cbase + ry1 * coarse.stride[1] + cx0 * coarse.stride[2];
            const C* c11 = cbase + ry1 * coarse.stride[1] + cx1 * coarse.stride[2];
            const F* fbase = static_cast<const F*>(fine.data) + idx * fine.stride[0]
                    + y * fine.stride[1] + x * fine.stride[2];
            float* optr = orow + x * out.stride[1];
            for (int64_t c = 0; c < 3; ++c) {
                const float up = (static_cast<float>(c00[c * coarse.stride[3]]) * w00
                                + static_cast<float>(c01[c * coarse.stride[3]]) * w01
                                + static_cast<float>(c10[c * coarse.stride[3]]) * w10
                                + static_cast<float>(c11[c * coarse.stride[3]]) * w11) * inv255;
                const float finev = static_cast<float>(fbase[c * fine.stride[3]]) * inv255;
                optr[c * out.stride[2]] = (finev - up) / (up + eps01);
            }
        }
    }
}

void gather_normalized_detail_band(const LpView& fine, const LpView& coarse, const LpView& winner,
                                   const LpView& x0, const LpView& x1, const LpView& fx,
                                   const LpView& y0, const LpView& y1, const LpView& fy,
                                   const LpView& out, int64_t rs, int64_t re) {
    require_ndim(fine, 4, "fine_stack");
    require_ndim(coarse, 4, "coarse_stack");
    require_ndim(winner, 2, "winner");
    require_ndim(x0, 1, "x0_arr");
    require_ndim(x1, 1, "x1_arr");
    require_ndim(fx, 1, "fx_arr");
    require_ndim(y0, 1, "y0_arr");
    require_ndim(y1, 1, "y1_arr");
    require_ndim(fy, 1, "fy_arr");
    require_ndim(out, 3, "detail_out");
    require_kind<kU8, kU16, kF32>(fine, "fine_stack");
    require_kind<kU8, kU16, kF32>(coarse, "coarse_stack");
    require_kind<kI16, kI32>(winner, "winner");
    require_kind<kI32>(x0, "x0_arr");
    require_kind<kI32>(x1, "x1_arr");
    require_kind<kI32>(y0, "y0_arr");
    require_kind<kI32>(y1, "y1_arr");
    require_kind<kF32>(fx, "fx_arr");
    require_kind<kF32>(fy, "fy_arr");
    require_kind<kF32>(out, "detail_out");
    const LpKind kf = kind_of(fine), kc = kind_of(coarse), kw = kind_of(winner);
    visit_kind(kf, [&](auto tag_f) {
        visit_kind(kc, [&](auto tag_c) {
            visit_kind(kw, [&](auto tag_w) {
                gather_normalized_detail_typed<std::decay_t<decltype(tag_f)>,
                                               std::decay_t<decltype(tag_c)>,
                                               std::decay_t<decltype(tag_w)>>(
                        fine, coarse, winner, x0, x1, fx, y0, y1, fy, out, rs, re);
            });
        });
    });
}

}  // namespace

}  // namespace openfocus::lp

namespace openfocus {
namespace {

namespace nb = nanobind;

using ConstAnyCpuArray = nb::ndarray<nb::ro, nb::device::cpu>;
using AnyCpuArray = nb::ndarray<nb::device::cpu>;

// Same view builder as the module-level GFG kernels, extended to the int16
// and 4-D shapes the live-preview stacks carry.
template <typename NDArray>
lp::LpView make_lp_view(const NDArray& arr) {
    lp::LpView view{};
    view.data = const_cast<void*>(static_cast<const void*>(arr.data()));
    view.ndim = static_cast<int>(arr.ndim());
    if (view.ndim < 1 || view.ndim > 4) {
        throw std::invalid_argument("Unsupported array ndim");
    }
    for (int i = 0; i < view.ndim; ++i) {
        view.shape[i] = static_cast<int64_t>(arr.shape(i));
        view.stride[i] = static_cast<int64_t>(arr.stride(i));
    }
    const auto dt = arr.dtype();
    if (dt == nb::dtype<uint8_t>()) {
        view.itemsize = 1;
    } else if (dt == nb::dtype<uint16_t>()) {
        view.itemsize = 2;
    } else if (dt == nb::dtype<int16_t>()) {
        view.itemsize = 2;
        view.is_signed = true;
    } else if (dt == nb::dtype<int32_t>()) {
        view.itemsize = 4;
        view.is_signed = true;
    } else if (dt == nb::dtype<float>()) {
        view.itemsize = 4;
        view.is_signed = true;
        view.is_float = true;
    } else {
        throw std::invalid_argument("Unsupported ndarray dtype");
    }
    return view;
}

// --------------------------------------------------------------------------
// nanobind wrappers (views extracted, then the GIL is released)
// --------------------------------------------------------------------------

void of_lp_update_max_py(ConstAnyCpuArray cur, AnyCpuArray best, AnyCpuArray win, int64_t idx) {
    const lp::LpView cv = make_lp_view(cur), bv = make_lp_view(best), wv = make_lp_view(win);
    nb::gil_scoped_release release;
    lp::update_max(cv, bv, wv, idx);
}

void of_lp_merge_max_py(ConstAnyCpuArray src_v, ConstAnyCpuArray src_i, AnyCpuArray dst_v,
                        AnyCpuArray dst_i) {
    const lp::LpView sv = make_lp_view(src_v), si = make_lp_view(src_i),
                    dv = make_lp_view(dst_v), di = make_lp_view(dst_i);
    nb::gil_scoped_release release;
    lp::merge_max(sv, si, dv, di);
}

void of_lp_argmax_u8_chunk_py(ConstAnyCpuArray w_sub, int64_t c_s, int64_t c_e,
                              AnyCpuArray best_out, AnyCpuArray win_out) {
    const lp::LpView wv = make_lp_view(w_sub), bv = make_lp_view(best_out), gv = make_lp_view(win_out);
    nb::gil_scoped_release release;
    lp::argmax_u8_chunk(wv, c_s, c_e, bv, gv);
}

void of_lp_gather_indexed_band_py(ConstAnyCpuArray stack_bgr, ConstAnyCpuArray indices,
                                  AnyCpuArray out, int64_t rs, int64_t re) {
    const lp::LpView sv = make_lp_view(stack_bgr), iv = make_lp_view(indices), ov = make_lp_view(out);
    nb::gil_scoped_release release;
    lp::gather_indexed_band(sv, iv, ov, rs, re);
}

void of_lp_gather_continuous_band_py(ConstAnyCpuArray stack_bgr, ConstAnyCpuArray depth,
                                     AnyCpuArray out, int64_t rs, int64_t re) {
    const lp::LpView sv = make_lp_view(stack_bgr), dv = make_lp_view(depth), ov = make_lp_view(out);
    nb::gil_scoped_release release;
    lp::gather_continuous_band(sv, dv, ov, rs, re);
}

void of_lp_gather_normalized_detail_band_py(ConstAnyCpuArray fine_stack, ConstAnyCpuArray coarse_stack,
                                            ConstAnyCpuArray winner, ConstAnyCpuArray x0_arr,
                                            ConstAnyCpuArray x1_arr, ConstAnyCpuArray fx_arr,
                                            ConstAnyCpuArray y0_arr, ConstAnyCpuArray y1_arr,
                                            ConstAnyCpuArray fy_arr, AnyCpuArray detail_out,
                                            int64_t rs, int64_t re) {
    const lp::LpView fv = make_lp_view(fine_stack), cv = make_lp_view(coarse_stack),
                    wv = make_lp_view(winner), x0v = make_lp_view(x0_arr),
                    x1v = make_lp_view(x1_arr), fxv = make_lp_view(fx_arr),
                    y0v = make_lp_view(y0_arr), y1v = make_lp_view(y1_arr),
                    fyv = make_lp_view(fy_arr), ov = make_lp_view(detail_out);
    nb::gil_scoped_release release;
    lp::gather_normalized_detail_band(fv, cv, wv, x0v, x1v, fxv, y0v, y1v, fyv, ov, rs, re);
}

}  // namespace

void register_live_preview_kernels(nb::module_& m) {
    m.def("of_lp_update_max", &of_lp_update_max_py);
    m.def("of_lp_merge_max", &of_lp_merge_max_py);
    m.def("of_lp_argmax_u8_chunk", &of_lp_argmax_u8_chunk_py);
    m.def("of_lp_gather_indexed_band", &of_lp_gather_indexed_band_py);
    m.def("of_lp_gather_continuous_band", &of_lp_gather_continuous_band_py);
    m.def("of_lp_gather_normalized_detail_band", &of_lp_gather_normalized_detail_band_py);
}

}  // namespace openfocus