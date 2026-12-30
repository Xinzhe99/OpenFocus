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
#include "thread_pool.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>

// Keep multiply and add separately rounded like the reference kernels;
// harmless where the build already passes -ffp-contract=off / /fp:strict.
#pragma STDC FP_CONTRACT OFF

namespace openfocus::lp {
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

// --------------------------------------------------------------------------
// of_lp_weber_response: |g - e| / (max(g, e) + 12) * 255 in float32, stored
// as uint8. Integer inputs keep every intermediate finite and within
// [0, 255), so the explicit round-half-to-even below matches np.rint without
// a libm call in the hot loop.
// --------------------------------------------------------------------------

inline std::uint8_t round_half_even_u8(float q) {
    const int whole = static_cast<int>(q);
    const float frac = q - static_cast<float>(whole);
    const int rounded = whole + ((frac > 0.5f || (frac == 0.5f && (whole & 1))) ? 1 : 0);
    return static_cast<std::uint8_t>(rounded < 0 ? 0 : (rounded > 255 ? 255 : rounded));
}

template <typename T>
void weber_response_typed(const LpView& gray, const LpView& expected, const LpView& out) {
    const int64_t h = gray.shape[0], w = gray.shape[1];
    const bool packed = gray.stride[1] == 1 && expected.stride[1] == 1 && out.stride[1] == 1;
    const T* gbase = static_cast<const T*>(gray.data);
    const T* ebase = static_cast<const T*>(expected.data);
    std::uint8_t* obase = static_cast<std::uint8_t*>(out.data);
    const int64_t gs0 = gray.stride[0], es0 = expected.stride[0], os0 = out.stride[0];
    const int64_t gs1 = packed ? 1 : gray.stride[1];
    const int64_t es1 = packed ? 1 : expected.stride[1];
    const int64_t os1 = packed ? 1 : out.stride[1];
    for (int64_t y = 0; y < h; ++y) {
        const T* grow = gbase + y * gs0;
        const T* erow = ebase + y * es0;
        std::uint8_t* orow = obase + y * os0;
        for (int64_t x = 0; x < w; ++x) {
            const float g = static_cast<float>(grow[x * gs1]);
            const float e = static_cast<float>(erow[x * es1]);
            const float q = std::fabs(g - e) / (std::max(g, e) + 12.0f) * 255.0f;
            orow[x * os1] = round_half_even_u8(q);
        }
    }
}

}  // namespace

// --------------------------------------------------------------------------
// of_lp_detail_energy_half: 2x2 Weber detail energy on a half-resolution grid.
// The addition order matches Python's left-to-right sum() of the four float32
// samples, so the float32 energy plane is bit-identical before cv2.blur.
// --------------------------------------------------------------------------

namespace {

inline float detail_energy_term(float value, float mean) {
    return std::fabs(value - mean) / (std::max(value, mean) + 25.5f);
}

template <typename Gray, typename Out>
void detail_energy_half_typed(const LpView& gray, const LpView& out) {
    const int64_t h = gray.shape[0], w = gray.shape[1];
    const int64_t out_h = std::max<int64_t>(1, h / 2), out_w = std::max<int64_t>(1, w / 2);
    const Gray* gbase = static_cast<const Gray*>(gray.data);
    Out* obase = static_cast<Out*>(out.data);
    const int64_t gs0 = gray.stride[0], gs1 = gray.stride[1];
    const int64_t os0 = out.stride[0], os1 = out.stride[1];
    for (int64_t oy = 0; oy < out_h; ++oy) {
        const int64_t y0 = std::min(2 * oy, h - 1);
        const int64_t y1 = std::min(y0 + 1, h - 1);
        const Gray* r0 = gbase + y0 * gs0;
        const Gray* r1 = gbase + y1 * gs0;
        Out* orow = obase + oy * os0;
        for (int64_t ox = 0; ox < out_w; ++ox) {
            const int64_t x0 = std::min(2 * ox, w - 1);
            const int64_t x1 = std::min(x0 + 1, w - 1);
            const float s0 = static_cast<float>(r0[x0 * gs1]);
            const float s1 = static_cast<float>(r0[x1 * gs1]);
            const float s2 = static_cast<float>(r1[x0 * gs1]);
            const float s3 = static_cast<float>(r1[x1 * gs1]);
            const float mean = (((s0 + s1) + s2) + s3) * 0.25f;
            const float t0 = detail_energy_term(s0, mean);
            const float t1 = detail_energy_term(s1, mean);
            const float t2 = detail_energy_term(s2, mean);
            const float t3 = detail_energy_term(s3, mean);
            orow[ox * os1] = static_cast<Out>((((t0 + t1) + t2) + t3) * 0.25f);
        }
    }
}

}  // namespace

void detail_energy_half(const LpView& gray, const LpView& out) {
    require_ndim(gray, 2, "gray");
    require_ndim(out, 2, "out");
    if (kind_of(gray) != kU8 || kind_of(out) != kF32) {
        throw std::invalid_argument("detail_energy_half requires uint8 gray and float32 out");
    }
    const int64_t h = gray.shape[0], w = gray.shape[1];
    if (h <= 0 || w <= 0) {
        throw std::invalid_argument("detail_energy_half requires a non-empty gray plane");
    }
    const int64_t out_h = std::max<int64_t>(1, h / 2), out_w = std::max<int64_t>(1, w / 2);
    if (out.shape[0] != out_h || out.shape[1] != out_w) {
        throw std::invalid_argument("detail_energy_half output shape must be half-resolution");
    }
    detail_energy_half_typed<std::uint8_t, float>(gray, out);
}

// --------------------------------------------------------------------------
// of_lp_detail_top2_u16: strict top-two scan over a (M, H, W) uint16 stack.
// Rows partition independently, so there is no chunk merge or scratch buffer.
// --------------------------------------------------------------------------

void detail_top2_u16(const LpView& d_sub, const LpView& det_best, const LpView& det_second,
                     const LpView& det_winner, int num_threads) {
    require_ndim(d_sub, 3, "d_sub");
    require_ndim(det_best, 2, "det_best");
    require_ndim(det_second, 2, "det_second");
    require_ndim(det_winner, 2, "det_winner");
    require_kind<kU16>(d_sub, "d_sub");
    require_kind<kU16>(det_best, "det_best");
    require_kind<kU16>(det_second, "det_second");
    require_kind<kI16>(det_winner, "det_winner");
    const int64_t frames = d_sub.shape[0];
    const int64_t height = d_sub.shape[1];
    const int64_t width = d_sub.shape[2];
    if (det_best.shape[0] != height || det_best.shape[1] != width
            || det_second.shape[0] != height || det_second.shape[1] != width
            || det_winner.shape[0] != height || det_winner.shape[1] != width) {
        throw std::invalid_argument("detail_top2_u16 outputs must match the (H, W) plane");
    }
    if (height <= 0 || width <= 0) {
        return;
    }
    const std::uint16_t* dbase = static_cast<const std::uint16_t*>(d_sub.data);
    std::uint16_t* bbase = static_cast<std::uint16_t*>(det_best.data);
    std::uint16_t* sbase = static_cast<std::uint16_t*>(det_second.data);
    std::int16_t* wbase = static_cast<std::int16_t*>(det_winner.data);
    const int64_t ds0 = d_sub.stride[0], ds1 = d_sub.stride[1], ds2 = d_sub.stride[2];
    const int64_t bs0 = det_best.stride[0], bs1 = det_best.stride[1];
    const int64_t ss0 = det_second.stride[0], ss1 = det_second.stride[1];
    const int64_t ws0 = det_winner.stride[0], ws1 = det_winner.stride[1];
    auto run_rows = [&](int64_t y0, int64_t y1) {
        for (int64_t y = y0; y < y1; ++y) {
            const std::uint16_t* drow = dbase + y * ds1;
            std::uint16_t* brow = bbase + y * bs0;
            std::uint16_t* srow = sbase + y * ss0;
            std::int16_t* wrow = wbase + y * ws0;
            for (int64_t x = 0; x < width; ++x) {
                const std::uint16_t* plane = drow + x * ds2;
                std::uint16_t best = 0, second = 0;
                std::int16_t winner = 0;
                for (int64_t i = 0; i < frames; ++i) {
                    const std::uint16_t det = plane[i * ds0];
                    if (det > best) {
                        second = best;
                        best = det;
                        winner = static_cast<std::int16_t>(i);
                    } else if (det > second) {
                        second = det;
                    }
                }
                brow[x * bs1] = best;
                srow[x * ss1] = second;
                wrow[x * ws1] = winner;
            }
        }
    };
    openfocus::parallel_bands(height, 64, num_threads, run_rows);
}

void weber_response(const LpView& gray, const LpView& expected, const LpView& out) {
    require_ndim(gray, 2, "gray");
    require_ndim(expected, 2, "expected");
    require_ndim(out, 2, "out");
    if (gray.shape[0] != expected.shape[0] || gray.shape[1] != expected.shape[1]
            || gray.shape[0] != out.shape[0] || gray.shape[1] != out.shape[1]) {
        throw std::invalid_argument("weber_response requires matching 2-D shapes");
    }
    const LpKind kg = kind_of(gray), ke = kind_of(expected), ko = kind_of(out);
    if ((kg != kU8 && kg != kU16) || ke != kg || ko != kU8) {
        throw std::invalid_argument("weber_response requires matching uint8/uint16 inputs and uint8 output");
    }
    if (gray.shape[0] <= 0 || gray.shape[1] <= 0) {
        return;
    }
    if (kg == kU8) {
        weber_response_typed<std::uint8_t>(gray, expected, out);
    } else {
        weber_response_typed<std::uint16_t>(gray, expected, out);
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

namespace {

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

}  // namespace

void merge_max(const LpView& src_v, const LpView& src_i, const LpView& dst_v, const LpView& dst_i) {
    require_ndim(src_v, 2, "src_v");
    require_ndim(src_i, 2, "src_i");
    require_ndim(dst_v, 2, "dst_v");
    require_ndim(dst_i, 2, "dst_i");
    require_kind<kU8, kU16, kF32>(src_v, "src_v");
    require_same_kind(dst_v, src_v, "dst_v");
    require_kind<kI16, kI32>(src_i, "src_i");
    require_same_kind(dst_i, src_i, "dst_i");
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

namespace {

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

}  // namespace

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
            if (!(d > 0.0f)) {
                i0 = i1 = 0;
                w1 = 0;
            } else if (d >= max_f) {
                i0 = i1 = m - 1;
                w1 = 0;
            } else {
                i0 = static_cast<int64_t>(d);
                i1 = i0 + 1;
                // Promote the float32 depth minus the integer index to float64:
                // every intermediate (the exact difference, the power-of-two
                // product, and the +0.5 for any value whose truncation is >= 1)
                // stays exact in float64, so double evaluation is faithful.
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

namespace {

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

}  // namespace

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

void raw_preview_gamma_bgr(const LpView& src_rgb, const LpView& dst_bgr,
                           float inv_gamma, float toe_slope, int num_threads) {
    require_ndim(src_rgb, 3, "src_rgb");
    require_ndim(dst_bgr, 3, "dst_bgr");
    require_kind<kF32>(src_rgb, "src_rgb");
    require_kind<kU8>(dst_bgr, "dst_bgr");
    const int64_t height = src_rgb.shape[0];
    const int64_t width = src_rgb.shape[1];
    if (src_rgb.shape[2] != 3 || dst_bgr.shape[2] != 3
            || dst_bgr.shape[0] != height || dst_bgr.shape[1] != width) {
        throw std::invalid_argument("raw preview gamma buffers must both be (H, W, 3)");
    }
    if (height == 0 || width == 0) {
        return;
    }
    const auto* sbase = static_cast<const float*>(src_rgb.data);
    auto* dbase = static_cast<std::uint8_t*>(dst_bgr.data);
    const int64_t ss0 = src_rgb.stride[0];
    const int64_t ss1 = src_rgb.stride[1];
    const int64_t ss2 = src_rgb.stride[2];
    const int64_t ds0 = dst_bgr.stride[0];
    const int64_t ds1 = dst_bgr.stride[1];
    const int64_t ds2 = dst_bgr.stride[2];
    const bool toe = toe_slope > 0.0f;
    const float threshold = static_cast<float>(0.0031308);
    auto run_rows = [&](int64_t y0, int64_t y1) {
        for (int64_t y = y0; y < y1; ++y) {
            const float* srow = sbase + y * ss0;
            std::uint8_t* drow = dbase + y * ds0;
            for (int64_t x = 0; x < width; ++x) {
                const float* pixel = srow + x * ss1;
                std::uint8_t* dest = drow + x * ds1;
                const float values[3] = {
                    pixel[2 * ss2], pixel[ss2], pixel[0],
                };
                for (int c = 0; c < 3; ++c) {
                    const float value = values[c];
                    float encoded;
                    if (toe) {
                        if (!(value > 0.0f)) {
                            encoded = 0.0f;
                        } else if (value <= threshold) {
                            encoded = toe_slope * value;
                        } else if (value >= 1.0f) {
                            encoded = 1.0f;
                        } else {
                            encoded = std::pow(value, inv_gamma);
                            encoded *= static_cast<float>(1.055);
                            encoded -= static_cast<float>(0.055);
                        }
                    } else {
                        if (!(value > 0.0f)) {
                            encoded = 0.0f;
                        } else if (value >= 1.0f) {
                            encoded = 1.0f;
                        } else {
                            encoded = std::pow(value, inv_gamma);
                        }
                    }
                    if (!(encoded > 0.0f)) {
                        encoded = 0.0f;
                    } else if (encoded > 1.0f) {
                        encoded = 1.0f;
                    }
                    encoded *= static_cast<float>(255.0);
                    dest[c * ds2] = static_cast<std::uint8_t>(std::nearbyintf(encoded));
                }
            }
        }
    };
    if (height >= 64) {
        openfocus::parallel_bands(height, 64, num_threads, run_rows);
    } else {
        run_rows(0, height);
    }
}

// --------------------------------------------------------------------------
// of_lp_weber_contrast_f32: |g - f| / (max(g, f) + 25.5) in float32.
// --------------------------------------------------------------------------

void weber_contrast_f32(const LpView& gray, const LpView& fine, const LpView& out_diff,
                        int num_threads) {
    require_ndim(gray, 2, "gray");
    require_ndim(fine, 2, "fine");
    require_ndim(out_diff, 2, "out_diff");
    require_kind<kF32>(gray, "gray");
    require_kind<kF32>(fine, "fine");
    require_kind<kF32>(out_diff, "out_diff");
    const int64_t h = gray.shape[0];
    const int64_t w = gray.shape[1];
    if (fine.shape[0] != h || fine.shape[1] != w ||
        out_diff.shape[0] != h || out_diff.shape[1] != w) {
        throw std::invalid_argument("weber_contrast_f32 shape mismatch");
    }
    const int64_t total = h * w;
    if (total == 0) {
        return;
    }
    const auto* gbase = static_cast<const float*>(gray.data);
    const auto* fbase = static_cast<const float*>(fine.data);
    auto* obase = static_cast<float*>(out_diff.data);
    const int64_t gs0 = gray.stride[0], gs1 = gray.stride[1];
    const int64_t fs0 = fine.stride[0], fs1 = fine.stride[1];
    const int64_t os0 = out_diff.stride[0], os1 = out_diff.stride[1];
    auto run_rows = [&](int64_t y0, int64_t y1) {
        for (int64_t y = y0; y < y1; ++y) {
            const float* grow = gbase + y * gs0;
            const float* frow = fbase + y * fs0;
            float* orow = obase + y * os0;
            for (int64_t x = 0; x < w; ++x) {
                const float g = grow[x * gs1];
                const float f = frow[x * fs1];
                const float diff = std::fabs(g - f);
                const float denom = std::max(g, f) + 25.5f;
                orow[x * os1] = diff / denom;
            }
        }
    };
    if (num_threads != 1 && total >= 65536) {
        openfocus::parallel_bands(h, 64, num_threads, run_rows);
    } else {
        run_rows(0, h);
    }
}

// --------------------------------------------------------------------------
// of_lp_accumulate_max_f32: sum_act += act; strict-greater best tracker.
// --------------------------------------------------------------------------

void accumulate_max_f32(const LpView& act, const LpView& sum_act, const LpView& best_act,
                        const LpView& best_idx, int16_t frame_idx, int num_threads) {
    require_ndim(act, 2, "act");
    require_ndim(sum_act, 2, "sum_act");
    require_ndim(best_act, 2, "best_act");
    require_ndim(best_idx, 2, "best_idx");
    require_kind<kF32>(act, "act");
    require_kind<kF32>(sum_act, "sum_act");
    require_kind<kF32>(best_act, "best_act");
    require_kind<kI16>(best_idx, "best_idx");
    const int64_t h = act.shape[0];
    const int64_t w = act.shape[1];
    if (sum_act.shape[0] != h || sum_act.shape[1] != w ||
        best_act.shape[0] != h || best_act.shape[1] != w ||
        best_idx.shape[0] != h || best_idx.shape[1] != w) {
        throw std::invalid_argument("accumulate_max_f32 shape mismatch");
    }
    const int64_t total = h * w;
    if (total == 0) {
        return;
    }
    const auto* abase = static_cast<const float*>(act.data);
    auto* sbase = static_cast<float*>(sum_act.data);
    auto* bbase = static_cast<float*>(best_act.data);
    auto* ibase = static_cast<std::int16_t*>(best_idx.data);
    const int64_t as0 = act.stride[0], as1 = act.stride[1];
    const int64_t ss0 = sum_act.stride[0], ss1 = sum_act.stride[1];
    const int64_t bs0 = best_act.stride[0], bs1 = best_act.stride[1];
    const int64_t is0 = best_idx.stride[0], is1 = best_idx.stride[1];
    auto run_rows = [&](int64_t y0, int64_t y1) {
        for (int64_t y = y0; y < y1; ++y) {
            const float* arow = abase + y * as0;
            float* srow = sbase + y * ss0;
            float* brow = bbase + y * bs0;
            std::int16_t* irow = ibase + y * is0;
            for (int64_t x = 0; x < w; ++x) {
                const float a = arow[x * as1];
                const int64_t xi = x * ss1;
                srow[xi] += a;
                const int64_t bi = x * bs1;
                if (a > brow[bi]) {
                    brow[bi] = a;
                    irow[x * is1] = frame_idx;
                }
            }
        }
    };
    if (num_threads != 1 && total >= 65536) {
        openfocus::parallel_bands(h, 64, num_threads, run_rows);
    } else {
        run_rows(0, h);
    }
}

// --------------------------------------------------------------------------
// of_lp_pyramid_weight_u8: fused pyramid detail weight from fine/up BGR u8.
// --------------------------------------------------------------------------

void pyramid_weight_u8(const LpView& fine_u8, const LpView& up_u8, const LpView& out_w_u8,
                       int num_threads) {
    if (fine_u8.ndim != 3 || up_u8.ndim != 3 || out_w_u8.ndim != 2) {
        throw std::invalid_argument("pyramid_weight_u8 expects (H, W, 3) and (H, W) views");
    }
    require_kind<kU8>(fine_u8, "fine_u8");
    require_kind<kU8>(up_u8, "up_u8");
    require_kind<kU8>(out_w_u8, "out_w_u8");
    const int64_t h = fine_u8.shape[0];
    const int64_t w = fine_u8.shape[1];
    if (fine_u8.shape[2] != 3 || up_u8.shape[0] != h || up_u8.shape[1] != w ||
        up_u8.shape[2] != 3 || out_w_u8.shape[0] != h || out_w_u8.shape[1] != w) {
        throw std::invalid_argument("pyramid_weight_u8 shape mismatch");
    }
    if (h <= 0 || w <= 0) {
        return;
    }
    const auto* fbase = static_cast<const std::uint8_t*>(fine_u8.data);
    const auto* ubase = static_cast<const std::uint8_t*>(up_u8.data);
    auto* obase = static_cast<std::uint8_t*>(out_w_u8.data);
    const float sqrt_scale = 255.0f / std::sqrt(3.0f);
    auto run_rows = [&](int64_t y0, int64_t y1) {
        for (int64_t y = y0; y < y1; ++y) {
            std::uint8_t* orow = obase + y * w;
            if (h > 2 && (y == 0 || y == h - 1)) {
                std::fill(orow, orow + w, std::uint8_t{0});
                continue;
            }
            const std::uint8_t* frow = fbase + y * w * 3;
            const std::uint8_t* urow = ubase + y * w * 3;
            for (int64_t x = 0; x < w; ++x) {
                if (w > 2 && (x == 0 || x == w - 1)) {
                    orow[x] = 0;
                    continue;
                }
                const int64_t i = x * 3;
                const float d0 = static_cast<float>(std::abs(int(frow[i]) - int(urow[i])));
                const float d1 = static_cast<float>(std::abs(int(frow[i + 1]) - int(urow[i + 1])));
                const float d2 = static_cast<float>(std::abs(int(frow[i + 2]) - int(urow[i + 2])));
                const float d = (d0 + d1) + d2;
                const float u0 = static_cast<float>(urow[i]);
                const float u1 = static_cast<float>(urow[i + 1]);
                const float u2 = static_cast<float>(urow[i + 2]);
                float den = (u0 + u1) + u2;
                den *= (1.0f / 3.0f);
                den += 25.5f;
                float val = std::sqrt(d / den) * sqrt_scale;
                val = std::clamp(val, 0.0f, 255.0f);
                orow[x] = static_cast<std::uint8_t>(val);
            }
        }
    };
    const int64_t total = h * w;
    if (num_threads != 1 && total >= 65536) {
        openfocus::parallel_bands(h, 64, num_threads, run_rows);
    } else {
        run_rows(0, h);
    }
}

}  // namespace openfocus::lp
