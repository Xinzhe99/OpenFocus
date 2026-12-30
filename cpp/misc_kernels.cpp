// Small per-band image kernels shared by the DCT, StackMFF, and image-utility
// Python modules. Float32/float64 operation order, integer wraparound, edge
// replication, and NaN handling are preserved so fusion output parity holds
// across the native and pure-NumPy dispatch tiers.

#include "misc_kernels.hpp"
#include "simd_dispatch.hpp"
#include "thread_pool.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <type_traits>
#include <vector>

namespace openfocus::misc {
namespace {

// float32(255.0 / 65535.0), the shared u16-to-float normalization scale.
constexpr float kScaleU16 = static_cast<float>(255.0 / 65535.0);

inline int64_t element_offset(const ArrayView& v, int64_t y, int64_t x, int64_t c = 0) {
    return y * v.stride[0] + x * v.stride[1] + (v.ndim == 3 ? c * v.stride[2] : 0);
}

template <typename T>
const T* row_base(const ArrayView& v, int64_t y) {
    return static_cast<const T*>(v.data) + y * v.stride[0];
}

// BT.601 integer luma of a BGR-order uint8 pixel, matching _bgr_pixel_u8:
// (B*3735 + G*19235 + R*9798 + 16384) >> 15 with uint32 wraparound.
inline uint32_t bgr_pixel_u8(const uint8_t* base, int64_t off, int64_t c_stride) {
    return (static_cast<uint32_t>(base[off]) * 3735u
            + static_cast<uint32_t>(base[off + c_stride]) * 19235u
            + static_cast<uint32_t>(base[off + 2 * c_stride]) * 9798u
            + 16384u) >> 15u;
}

// BT.601 luma of an RGB-order uint8 pixel, matching _bt601_u8_luma.
inline float bt601_u8_luma(uint8_t r, uint8_t g, uint8_t b) {
    const int64_t sum = static_cast<int64_t>(r) * 9798 + static_cast<int64_t>(g) * 19235
                      + static_cast<int64_t>(b) * 3735 + 16384;
    return static_cast<float>(sum >> 15) / 255.0f;
}

// Gain clamp matching _write_bgr_f32: NaN passes through; otherwise the value
// is multiplied by the gain and clamped with ordered min/max comparisons.
inline float write_channel(float v, float g32, float top, bool has_gain) {
    if (!has_gain || v != v) {
        return v;
    }
    const float scaled = v * g32;
    const float raised = (scaled > 0.0f) ? scaled : 0.0f;
    return (raised < top) ? raised : top;
}

template <typename Acc>
void block_var_u8_core(const ArrayView& src, int64_t orig_h, int64_t orig_w, int64_t block_size,
                       const ArrayView& out_var, int64_t by_start, int64_t by_stop, bool bgr,
                       Acc* sx, Acc* sx2) {
    const int64_t map_w = out_var.shape[1];
    const int64_t full_by = orig_h / block_size;
    const int64_t full_bx = orig_w / block_size;
    const float inv = static_cast<float>(1.0) / static_cast<float>(block_size * block_size);
    const int64_t max_y = orig_h - 1;
    const int64_t max_x = orig_w - 1;
    const Acc zero = static_cast<Acc>(0);
    const int64_t s0 = src.stride[0], s1 = src.stride[1], s2 = src.stride[2];
    for (int64_t by = by_start; by < by_stop; ++by) {
        std::fill(sx, sx + map_w, zero);
        std::fill(sx2, sx2 + map_w, zero);
        const int64_t y0 = by * block_size;
        const bool interior_y = by < full_by;
        for (int64_t dy = 0; dy < block_size; ++dy) {
            const int64_t yy = interior_y ? (y0 + dy) : ((y0 + dy < orig_h) ? (y0 + dy) : max_y);
            for (int64_t bx = 0; bx < full_bx; ++bx) {
                const int64_t x0 = bx * block_size;
                Acc rsx = zero, rsx2 = zero;
                for (int64_t dx = 0; dx < block_size; ++dx) {
                    const Acc v = zero + static_cast<Acc>(
                        bgr ? bgr_pixel_u8(static_cast<const uint8_t*>(src.data),
                                           yy * s0 + (x0 + dx) * s1, s2)
                            : static_cast<uint32_t>(static_cast<const uint8_t*>(src.data)
                                                       [yy * s0 + (x0 + dx) * s1]));
                    rsx = static_cast<Acc>(rsx + v);
                    rsx2 = static_cast<Acc>(rsx2 + v * v);
                }
                sx[static_cast<size_t>(bx)] = static_cast<Acc>(sx[static_cast<size_t>(bx)] + rsx);
                sx2[static_cast<size_t>(bx)] = static_cast<Acc>(sx2[static_cast<size_t>(bx)] + rsx2);
            }
            for (int64_t bx = full_bx; bx < map_w; ++bx) {
                const int64_t x0 = bx * block_size;
                Acc rsx = zero, rsx2 = zero;
                for (int64_t dx = 0; dx < block_size; ++dx) {
                    const int64_t xx = (x0 + dx < orig_w) ? (x0 + dx) : max_x;
                    const Acc v = zero + static_cast<Acc>(
                        bgr ? bgr_pixel_u8(static_cast<const uint8_t*>(src.data), yy * s0 + xx * s1, s2)
                            : static_cast<uint32_t>(static_cast<const uint8_t*>(src.data)[yy * s0 + xx * s1]));
                    rsx = static_cast<Acc>(rsx + v);
                    rsx2 = static_cast<Acc>(rsx2 + v * v);
                }
                sx[static_cast<size_t>(bx)] = static_cast<Acc>(sx[static_cast<size_t>(bx)] + rsx);
                sx2[static_cast<size_t>(bx)] = static_cast<Acc>(sx2[static_cast<size_t>(bx)] + rsx2);
            }
        }
        float* out_base = static_cast<float*>(out_var.data);
        const int64_t os0 = out_var.stride[0], os1 = out_var.stride[1];
        for (int64_t bx = 0; bx < map_w; ++bx) {
            const float mean = static_cast<float>(sx[static_cast<size_t>(bx)]) * inv;
            out_base[by * os0 + bx * os1] =
                static_cast<float>(sx2[static_cast<size_t>(bx)]) * inv - mean * mean;
        }
    }
}

void validate_block_dims(const ArrayView& out_var, int64_t orig_h, int64_t orig_w, int64_t block_size) {
    if (block_size < 1 || orig_h < 1 || orig_w < 1) {
        throw std::invalid_argument("block variance requires positive geometry");
    }
    if (out_var.itemsize != 4 || !out_var.is_float || out_var.ndim < 2) {
        throw std::invalid_argument("block variance output must be float32");
    }
}

}  // namespace

void block_variance_u8_band(const ArrayView& src, int64_t orig_h, int64_t orig_w,
                            int64_t block_size, const ArrayView& out_var,
                            int64_t by_start, int64_t by_stop, bool bgr) {
    validate_block_dims(out_var, orig_h, orig_w, block_size);
    if (src.itemsize != 1 || (bgr ? src.ndim != 3 : src.ndim != 2)) {
        throw std::invalid_argument("block variance source must be uint8 with matching rank");
    }
    const int64_t map_w = out_var.shape[1];
    if (block_size <= 16) {
        std::vector<uint32_t> sx(static_cast<size_t>(map_w)), sx2(static_cast<size_t>(map_w));
        block_var_u8_core(src, orig_h, orig_w, block_size, out_var, by_start, by_stop, bgr,
                          sx.data(), sx2.data());
    } else {
        std::vector<double> sx(static_cast<size_t>(map_w)), sx2(static_cast<size_t>(map_w));
        block_var_u8_core(src, orig_h, orig_w, block_size, out_var, by_start, by_stop, bgr,
                          sx.data(), sx2.data());
    }
}

void block_variance_f32(const ArrayView& gray, int64_t orig_h, int64_t orig_w,
                        int64_t block_size, const ArrayView& out_var) {
    validate_block_dims(out_var, orig_h, orig_w, block_size);
    if (gray.itemsize != 4 || !gray.is_float || gray.ndim != 2) {
        throw std::invalid_argument("block variance input must be float32 2-D");
    }
    const int64_t map_h = out_var.shape[0], map_w = out_var.shape[1];
    const int64_t full_by = orig_h / block_size;
    const int64_t full_bx = orig_w / block_size;
    const float inv_side = static_cast<float>(1.0) / static_cast<float>(block_size);
    const int64_t max_y = orig_h - 1;
    const int64_t max_x = orig_w - 1;
    const int64_t gs0 = gray.stride[0], gs1 = gray.stride[1];
    std::vector<float> col_s(static_cast<size_t>(map_w), 0.0f), col_s2(static_cast<size_t>(map_w), 0.0f);
    for (int64_t by = 0; by < map_h; ++by) {
        std::fill(col_s.begin(), col_s.end(), 0.0f);
        std::fill(col_s2.begin(), col_s2.end(), 0.0f);
        const int64_t y0 = by * block_size;
        const bool interior_y = by < full_by;
        for (int64_t dy = 0; dy < block_size; ++dy) {
            const int64_t yy = interior_y ? (y0 + dy) : ((y0 + dy < orig_h) ? (y0 + dy) : max_y);
            const float* row = static_cast<const float*>(gray.data) + yy * gs0;
            for (int64_t bx = 0; bx < full_bx; ++bx) {
                const float* seg = row + (bx * block_size) * gs1;
                float rs = 0.0f, rs2 = 0.0f;
                for (int64_t dx = 0; dx < block_size; ++dx) {
                    const float v = seg[dx * gs1];
                    rs = rs + v;
                    rs2 = rs2 + v * v;
                }
                col_s[static_cast<size_t>(bx)] = col_s[static_cast<size_t>(bx)] + rs * inv_side;
                col_s2[static_cast<size_t>(bx)] = col_s2[static_cast<size_t>(bx)] + rs2 * inv_side;
            }
            for (int64_t bx = full_bx; bx < map_w; ++bx) {
                const int64_t x0 = bx * block_size;
                float rs = 0.0f, rs2 = 0.0f;
                for (int64_t dx = 0; dx < block_size; ++dx) {
                    const int64_t xx = (x0 + dx < orig_w) ? (x0 + dx) : max_x;
                    const float v = row[xx * gs1];
                    rs = rs + v;
                    rs2 = rs2 + v * v;
                }
                col_s[static_cast<size_t>(bx)] = col_s[static_cast<size_t>(bx)] + rs * inv_side;
                col_s2[static_cast<size_t>(bx)] = col_s2[static_cast<size_t>(bx)] + rs2 * inv_side;
            }
        }
        float* out_base = static_cast<float*>(out_var.data);
        const int64_t os0 = out_var.stride[0], os1 = out_var.stride[1];
        for (int64_t bx = 0; bx < map_w; ++bx) {
            const float mean = col_s[static_cast<size_t>(bx)] * inv_side;
            out_base[by * os0 + bx * os1] =
                col_s2[static_cast<size_t>(bx)] * inv_side - mean * mean;
        }
    }
}

void dct_argmax_update_blocks(const ArrayView& var_map, const ArrayView& max_var,
                              const ArrayView& best_idx, int64_t frame_idx) {
    if (var_map.ndim != 2 || max_var.ndim != 2 || best_idx.ndim != 2) {
        throw std::invalid_argument("argmax update needs 2-D maps");
    }
    if ((var_map.itemsize != 4 || !var_map.is_float) || (max_var.itemsize != 4 || !max_var.is_float)
            || (best_idx.itemsize != 4 || best_idx.is_float || !best_idx.is_signed)) {
        throw std::invalid_argument("argmax update needs float32 maps and an int32 index map");
    }
    const int64_t h = var_map.shape[0], w = var_map.shape[1];
    if (max_var.shape[0] != h || max_var.shape[1] != w || best_idx.shape[0] != h
            || best_idx.shape[1] != w) {
        throw std::invalid_argument("argmax update maps must share one shape");
    }
    const float* vbase = static_cast<const float*>(var_map.data);
    float* mbase = static_cast<float*>(max_var.data);
    int32_t* bbase = static_cast<int32_t*>(best_idx.data);
    const int64_t vs0 = var_map.stride[0], vs1 = var_map.stride[1];
    const int64_t ms0 = max_var.stride[0], ms1 = max_var.stride[1];
    const int64_t bs0 = best_idx.stride[0], bs1 = best_idx.stride[1];
    const int32_t frame = static_cast<int32_t>(frame_idx);
    for (int64_t y = 0; y < h; ++y) {
        const float* vrow = vbase + y * vs0;
        float* mrow = mbase + y * ms0;
        int32_t* brow = bbase + y * bs0;
        for (int64_t x = 0; x < w; ++x) {
            const float v = vrow[x * vs1];
            if (v > mrow[x * ms1]) {
                mrow[x * ms1] = v;
                brow[x * bs1] = frame;
            }
        }
    }
}

void dct_median_filter_i32_band(const ArrayView& src, const ArrayView& dst, int64_t ksize,
                                int64_t y_start, int64_t y_stop) {
    if (src.ndim != 2 || dst.ndim != 2
            || (src.itemsize != 4 || src.is_float || !src.is_signed)
            || (dst.itemsize != 4 || dst.is_float || !dst.is_signed)) {
        throw std::invalid_argument("median filter needs int32 2-D buffers");
    }
    const int64_t h = src.shape[0], w = src.shape[1];
    if (dst.shape[0] != h || dst.shape[1] != w) {
        throw std::invalid_argument("median filter buffers must share one shape");
    }
    const int64_t ss0 = src.stride[0], ss1 = src.stride[1];
    const int64_t ds0 = dst.stride[0], ds1 = dst.stride[1];
    const int32_t* sbase = static_cast<const int32_t*>(src.data);
    int32_t* dbase = static_cast<int32_t*>(dst.data);
    if (ksize <= 1) {
        for (int64_t y = y_start; y < y_stop; ++y) {
            const int32_t* srow = sbase + y * ss0;
            int32_t* drow = dbase + y * ds0;
            for (int64_t x = 0; x < w; ++x) {
                drow[x * ds1] = srow[x * ss1];
            }
        }
        return;
    }
    const int64_t r = ksize >> 1;
    // Callers pass odd window sizes, so the 2r+1 window equals ksize exactly.
    const int64_t side = 2 * r + 1;
    const int64_t win_n = side * side;
    const int64_t mid = win_n >> 1;
    const int64_t y_lo = (h > 2 * r) ? r : h;
    const int64_t x_lo = (w > 2 * r) ? r : w;
    const int64_t y_hi = std::max(y_lo, h - r);
    const int64_t x_hi = std::max(x_lo, w - r);
    const auto clamp_i = [](int64_t i, int64_t n) { return i < 0 ? 0 : (i >= n ? n - 1 : i); };
    std::vector<int32_t> buf(static_cast<size_t>(win_n));
    std::vector<const int32_t*> row_ptrs(static_cast<size_t>(side));
    int32_t* b = buf.data();
    for (int64_t y = y_start; y < y_stop; ++y) {
        const bool interior_y = y_lo <= y && y < y_hi;
        for (int64_t dy = -r; dy <= r; ++dy) {
            const int64_t yy = interior_y ? (y + dy) : clamp_i(y + dy, h);
            row_ptrs[static_cast<size_t>(dy + r)] = sbase + yy * ss0;
        }
        int32_t* drow = dbase + y * ds0;
        for (int64_t x = 0; x < w; ++x) {
            const int32_t center = sbase[y * ss0 + x * ss1];
            const bool interior = interior_y && (x_lo <= x) && (x < x_hi);
            bool uniform = true;
            int64_t pos = 0;
            if (interior) {
                for (int64_t dy = -r; dy <= r; ++dy) {
                    const int32_t* srow = row_ptrs[static_cast<size_t>(dy + r)];
                    for (int64_t dx = -r; dx <= r; ++dx) {
                        const int32_t v = srow[(x + dx) * ss1];
                        uniform = uniform && (v == center);
                        b[static_cast<size_t>(pos++)] = v;
                    }
                }
            } else {
                for (int64_t dy = -r; dy <= r; ++dy) {
                    const int32_t* srow = row_ptrs[static_cast<size_t>(dy + r)];
                    for (int64_t dx = -r; dx <= r; ++dx) {
                        const int32_t v = srow[clamp_i(x + dx, w) * ss1];
                        uniform = uniform && (v == center);
                        b[static_cast<size_t>(pos++)] = v;
                    }
                }
            }
            if (uniform) {
                drow[x * ds1] = center;
            } else {
                std::nth_element(b, b + mid, b + win_n);
                drow[x * ds1] = b[mid];
            }
        }
    }
}

template <typename SrcT, typename DstT>
void copy_selected_blocks_typed(const ArrayView& src, const ArrayView& final_idx,
                                const ArrayView& dst, int64_t orig_h, int64_t orig_w,
                                int64_t block_size, int64_t frame_idx, bool scale) {
    const int64_t map_h = final_idx.shape[0], map_w = final_idx.shape[1];
    const int64_t ss0 = src.stride[0], ss1 = src.stride[1], ss2 = src.stride[2];
    const int64_t ds0 = dst.stride[0], ds1 = dst.stride[1], ds2 = dst.stride[2];
    const int64_t is0 = final_idx.stride[0], is1 = final_idx.stride[1];
    const int32_t* ibase = static_cast<const int32_t*>(final_idx.data);
    const SrcT* sbase = static_cast<const SrcT*>(src.data);
    DstT* dbase = static_cast<DstT*>(dst.data);
    // Packed 3-channel rows copy each matching run with a single memcpy.
    const bool packed = std::is_same_v<SrcT, DstT> && !scale && ss1 == 3 && ss2 == 1
                        && ds1 == 3 && ds2 == 1;
    const int32_t frame = static_cast<int32_t>(frame_idx);
    for (int64_t by = 0; by < map_h; ++by) {
        const int32_t* idx_row = ibase + by * is0;
        int64_t bx = 0;
        while (bx < map_w) {
            if (idx_row[bx * is1] != frame) {
                ++bx;
                continue;
            }
            const int64_t first_bx = bx;
            ++bx;
            while (bx < map_w && idx_row[bx * is1] == frame) {
                ++bx;
            }
            const int64_t x0 = first_bx * block_size;
            const int64_t x1 = std::min(orig_w, bx * block_size);
            if (x0 >= x1) {
                continue;
            }
            const int64_t y_end = std::min(orig_h, (by + 1) * block_size);
            for (int64_t y = by * block_size; y < y_end; ++y) {
                const SrcT* srow = sbase + y * ss0;
                DstT* drow = dbase + y * ds0;
                if (packed) {
                    std::memcpy(drow + x0 * 3, srow + x0 * 3,
                                static_cast<size_t>(x1 - x0) * 3 * sizeof(SrcT));
                    continue;
                }
                for (int64_t x = x0; x < x1; ++x) {
                    for (int64_t c = 0; c < 3; ++c) {
                        const SrcT v = srow[x * ss1 + c * ss2];
                        if (scale) {
                            drow[x * ds1 + c * ds2] = static_cast<float>(v) * kScaleU16;
                        } else {
                            drow[x * ds1 + c * ds2] = static_cast<DstT>(v);
                        }
                    }
                }
            }
        }
    }
}

void dct_copy_selected_blocks(const ArrayView& src, const ArrayView& final_idx,
                              const ArrayView& dst, int64_t orig_h, int64_t orig_w,
                              int64_t block_size, int64_t frame_idx, bool is_u16) {
    if (block_size < 1 || orig_h < 1 || orig_w < 1) {
        throw std::invalid_argument("block copy requires positive geometry");
    }
    if (src.ndim != 3 || dst.ndim != 3 || final_idx.ndim != 2) {
        throw std::invalid_argument("block copy needs 3-D source/destination and a 2-D index map");
    }
    if (src.shape[0] < orig_h || src.shape[1] < orig_w || src.shape[2] < 3
            || dst.shape[0] < orig_h || dst.shape[1] < orig_w || dst.shape[2] < 3) {
        throw std::invalid_argument("block copy buffers must cover the original geometry");
    }
    if (final_idx.itemsize != 4 || final_idx.is_float || !final_idx.is_signed) {
        throw std::invalid_argument("block copy index map must be int32");
    }
    const bool dst_f32 = dst.itemsize == 4 && dst.is_float;
    if (is_u16) {
        if (src.itemsize != 2 || !dst_f32) {
            throw std::invalid_argument("u16 block copy needs a uint16 source and float32 destination");
        }
        copy_selected_blocks_typed<uint16_t, float>(src, final_idx, dst, orig_h, orig_w,
                                                    block_size, frame_idx, true);
    } else if (src.itemsize == 1) {
        if (dst.itemsize == 1) {
            copy_selected_blocks_typed<uint8_t, uint8_t>(src, final_idx, dst, orig_h, orig_w,
                                                         block_size, frame_idx, false);
        } else if (dst_f32) {
            copy_selected_blocks_typed<uint8_t, float>(src, final_idx, dst, orig_h, orig_w,
                                                       block_size, frame_idx, false);
        } else {
            throw std::invalid_argument("block copy destination must be uint8 or float32");
        }
    } else if (src.itemsize == 4 && src.is_float) {
        if (!dst_f32) {
            throw std::invalid_argument("float32 block copy needs a float32 destination");
        }
        copy_selected_blocks_typed<float, float>(src, final_idx, dst, orig_h, orig_w,
                                                 block_size, frame_idx, false);
    } else {
        throw std::invalid_argument("block copy source must be uint8, uint16, or float32");
    }
}

namespace {

template <typename T>
float read_pack_sample(const ArrayView& src, int64_t y, int64_t x, int64_t c, bool is_u16) {
    const T value = static_cast<const T*>(src.data)[element_offset(src, y, x, c)];
    if constexpr (std::is_same_v<T, uint16_t>) {
        return (is_u16 ? static_cast<float>(value) * kScaleU16 : static_cast<float>(value));
    } else {
        (void) is_u16;
        return static_cast<float>(value);
    }
}

int64_t read_index(const ArrayView& v, int64_t i) {
    if (v.itemsize != 4) {
        throw std::invalid_argument("index arrays must be int32");
    }
    return static_cast<const int32_t*>(v.data)[i * v.stride[0]];
}

// RGB source (channel 0 = R) read as (b, g, r): b = ch2, g = ch1, r = ch0.
template <typename T>
void pack_rows_typed(const ArrayView& src, int64_t y_start, int64_t y_stop,
                     const ArrayView& dst, bool rgb, bool is_u16) {
    // RGB source reads (b, g, r) = (ch2, ch1, ch0); BGR source is the identity.
    const int64_t c0 = rgb ? 2 : 0, c2 = rgb ? 0 : 2;
    const int64_t ds2 = dst.stride[2];
    for (int64_t y = y_start; y < y_stop; ++y) {
        const int64_t dy = y - y_start;
        for (int64_t x = 0; x < src.shape[1]; ++x) {
            float* drow = static_cast<float*>(dst.data) + element_offset(dst, dy, x, 0);
            drow[0] = read_pack_sample<T>(src, y, x, c0, is_u16);
            drow[ds2] = read_pack_sample<T>(src, y, x, 1, is_u16);
            drow[2 * ds2] = read_pack_sample<T>(src, y, x, c2, is_u16);
        }
    }
}

template <typename T>
void pack_window_typed(const ArrayView& src, int64_t y0, int64_t x0, int64_t h, int64_t w,
                       const ArrayView& dst, double gain, bool is_u16, bool to_f32) {
    // The gain flag compares the original float64 gain against 1.0 before
    // casting the multiplier to float32.
    const float g32 = static_cast<float>(gain);
    const bool has_gain = gain != 1.0;
    const float top = 255.0f;
    const int64_t ds2 = dst.stride[2];
    for (int64_t dy = 0; dy < h; ++dy) {
        const int64_t sy = y0 + dy;
        for (int64_t dx = 0; dx < w; ++dx) {
            const int64_t sx = x0 + dx;
            if (to_f32) {
                const float b = read_pack_sample<T>(src, sy, sx, 2, is_u16);
                const float g = read_pack_sample<T>(src, sy, sx, 1, is_u16);
                const float r = read_pack_sample<T>(src, sy, sx, 0, is_u16);
                float* drow = static_cast<float*>(dst.data) + element_offset(dst, dy, dx, 0);
                drow[0] = write_channel(b, g32, top, has_gain);
                drow[ds2] = write_channel(g, g32, top, has_gain);
                drow[2 * ds2] = write_channel(r, g32, top, has_gain);
            } else {
                uint8_t* drow = static_cast<uint8_t*>(dst.data) + element_offset(dst, dy, dx, 0);
                drow[0] = static_cast<uint8_t>(static_cast<const T*>(src.data)[element_offset(src, sy, sx, 2)]);
                drow[ds2] = static_cast<uint8_t>(static_cast<const T*>(src.data)[element_offset(src, sy, sx, 1)]);
                drow[2 * ds2] = static_cast<uint8_t>(static_cast<const T*>(src.data)[element_offset(src, sy, sx, 0)]);
            }
        }
    }
}

template <typename T>
void pack_indexed_typed(const ArrayView& src, const ArrayView& rows, const ArrayView& cols,
                        const ArrayView& dst, double gain, bool is_u16, bool to_f32) {
    const int64_t n_rows = rows.shape[0], n_cols = cols.shape[0];
    const float g32 = static_cast<float>(gain);
    const bool has_gain = gain != 1.0;
    const float top = 255.0f;
    const int64_t ds2 = dst.stride[2];
    for (int64_t dy = 0; dy < n_rows; ++dy) {
        const int64_t sy = read_index(rows, dy);
        for (int64_t dx = 0; dx < n_cols; ++dx) {
            const int64_t sx = read_index(cols, dx);
            if (to_f32) {
                const float b = read_pack_sample<T>(src, sy, sx, 2, is_u16);
                const float g = read_pack_sample<T>(src, sy, sx, 1, is_u16);
                const float r = read_pack_sample<T>(src, sy, sx, 0, is_u16);
                float* drow = static_cast<float*>(dst.data) + element_offset(dst, dy, dx, 0);
                drow[0] = write_channel(b, g32, top, has_gain);
                drow[ds2] = write_channel(g, g32, top, has_gain);
                drow[2 * ds2] = write_channel(r, g32, top, has_gain);
            } else {
                uint8_t* drow = static_cast<uint8_t*>(dst.data) + element_offset(dst, dy, dx, 0);
                drow[0] = static_cast<uint8_t>(static_cast<const T*>(src.data)[element_offset(src, sy, sx, 2)]);
                drow[ds2] = static_cast<uint8_t>(static_cast<const T*>(src.data)[element_offset(src, sy, sx, 1)]);
                drow[2 * ds2] = static_cast<uint8_t>(static_cast<const T*>(src.data)[element_offset(src, sy, sx, 0)]);
            }
        }
    }
}

template <typename T>
double sum_2d_norm_typed(const ArrayView& arr, int64_t start, int64_t stop) {
    const T* base = static_cast<const T*>(arr.data);
    const int64_t s0 = arr.stride[0], s1 = arr.stride[1];
    const int64_t width = arr.shape[1];
    const int64_t width4 = width & ~static_cast<int64_t>(3);
    double total = 0.0;
    for (int64_t y = start; y < stop; ++y) {
        const T* row = base + y * s0;
        double s0acc = 0.0, s1acc = 0.0, s2acc = 0.0, s3acc = 0.0;
        for (int64_t x = 0; x < width4; x += 4) {
            s0acc += static_cast<double>(static_cast<float>(row[x * s1]) * kScaleU16);
            s1acc += static_cast<double>(static_cast<float>(row[(x + 1) * s1]) * kScaleU16);
            s2acc += static_cast<double>(static_cast<float>(row[(x + 2) * s1]) * kScaleU16);
            s3acc += static_cast<double>(static_cast<float>(row[(x + 3) * s1]) * kScaleU16);
        }
        double row_sum = (s0acc + s1acc) + (s2acc + s3acc);
        for (int64_t x = width4; x < width; ++x) {
            row_sum += static_cast<double>(static_cast<float>(row[x * s1]) * kScaleU16);
        }
        total += row_sum;
    }
    return total;
}

template <typename T>
double sum_3ch_norm_typed(const ArrayView& arr, int64_t start, int64_t stop) {
    const T* base = static_cast<const T*>(arr.data);
    const int64_t s0 = arr.stride[0], s1 = arr.stride[1], s2 = arr.stride[2];
    const int64_t width = arr.shape[1];
    double total = 0.0;
    for (int64_t y = start; y < stop; ++y) {
        const T* row = base + y * s0;
        double s0acc = 0.0, s1acc = 0.0, s2acc = 0.0;
        for (int64_t x = 0; x < width; ++x) {
            const int64_t off = x * s1;
            s0acc += static_cast<double>(static_cast<float>(row[off]) * kScaleU16);
            s1acc += static_cast<double>(static_cast<float>(row[off + s2]) * kScaleU16);
            s2acc += static_cast<double>(static_cast<float>(row[off + 2 * s2]) * kScaleU16);
        }
        total += (s0acc + s1acc) + s2acc;
    }
    return total;
}

template <typename T>
void apply_lut_bgr_rev_typed(const ArrayView& src, const ArrayView& lut, const ArrayView& dst,
                             int64_t start, int64_t stop) {
    const T* lbase = static_cast<const T*>(lut.data);
    for (int64_t y = start; y < stop; ++y) {
        for (int64_t x = 0; x < src.shape[1]; ++x) {
            const int64_t soff = element_offset(src, y, x, 0);
            const T v0 = static_cast<const T*>(src.data)[soff + 2 * src.stride[2]];
            const T v1 = static_cast<const T*>(src.data)[soff + src.stride[2]];
            const T v2 = static_cast<const T*>(src.data)[soff];
            T* drow = static_cast<T*>(dst.data) + element_offset(dst, y, x, 0);
            const int64_t ds2 = dst.stride[2];
            drow[0] = lbase[static_cast<size_t>(v0)];
            drow[ds2] = lbase[static_cast<size_t>(v1)];
            drow[2 * ds2] = lbase[static_cast<size_t>(v2)];
        }
    }
}

template <typename T>
void apply_lut_exchange_typed(const ArrayView& image, const ArrayView& lut, int64_t start, int64_t stop) {
    const T* lbase = static_cast<const T*>(lut.data);
    for (int64_t y = start; y < stop; ++y) {
        for (int64_t x = 0; x < image.shape[1]; ++x) {
            const int64_t off = element_offset(image, y, x, 0);
            // Read every channel before writing any, like the tuple assignment.
            const T red = static_cast<const T*>(image.data)[off];
            const T mid = static_cast<const T*>(image.data)[off + image.stride[2]];
            const T blue = static_cast<const T*>(image.data)[off + 2 * image.stride[2]];
            T* row = static_cast<T*>(image.data) + off;
            row[0] = lbase[static_cast<size_t>(blue)];
            row[image.stride[2]] = lbase[static_cast<size_t>(mid)];
            row[2 * image.stride[2]] = lbase[static_cast<size_t>(red)];
        }
    }
}

template <typename T>
void apply_lut_bgra_typed(const ArrayView& src, const ArrayView& lut, const ArrayView& dst,
                          int64_t start, int64_t stop) {
    const T* lbase = static_cast<const T*>(lut.data);
    for (int64_t y = start; y < stop; ++y) {
        for (int64_t x = 0; x < src.shape[1]; ++x) {
            const int64_t soff = element_offset(src, y, x, 0);
            const int64_t doff = element_offset(dst, y, x, 0);
            for (int64_t c = 0; c < 3; ++c) {
                static_cast<T*>(dst.data)[doff + c * dst.stride[2]] =
                    lbase[static_cast<size_t>(static_cast<const T*>(src.data)[soff + c * src.stride[2]])];
            }
            static_cast<T*>(dst.data)[doff + 3 * dst.stride[2]] =
                static_cast<const T*>(src.data)[soff + 3 * src.stride[2]];
        }
    }
}

}  // namespace

void smf_pack_rgb_window(const ArrayView& src, int64_t y0, int64_t x0, int64_t h, int64_t w,
                         const ArrayView& dst, double gain, bool is_u16, bool to_f32) {
    if (src.itemsize != 1 && src.itemsize != 2) {
        throw std::invalid_argument("pack source must be uint8 or uint16");
    }
    if (to_f32 ? (dst.itemsize != 4 || !dst.is_float) : dst.itemsize != 1) {
        throw std::invalid_argument("pack destination has the wrong dtype");
    }
    if (src.itemsize == 2) {
        pack_window_typed<uint16_t>(src, y0, x0, h, w, dst, gain, is_u16, to_f32);
    } else {
        pack_window_typed<uint8_t>(src, y0, x0, h, w, dst, gain, is_u16, to_f32);
    }
}

void smf_pack_rgb_indexed(const ArrayView& src, const ArrayView& rows, const ArrayView& cols,
                          const ArrayView& dst, double gain, bool is_u16, bool to_f32) {
    if (src.itemsize != 1 && src.itemsize != 2) {
        throw std::invalid_argument("pack source must be uint8 or uint16");
    }
    if (rows.ndim != 1 || cols.ndim != 1) {
        throw std::invalid_argument("pack index arrays must be 1-D");
    }
    if (to_f32 ? (dst.itemsize != 4 || !dst.is_float) : dst.itemsize != 1) {
        throw std::invalid_argument("pack destination has the wrong dtype");
    }
    if (src.itemsize == 2) {
        pack_indexed_typed<uint16_t>(src, rows, cols, dst, gain, is_u16, to_f32);
    } else {
        pack_indexed_typed<uint8_t>(src, rows, cols, dst, gain, is_u16, to_f32);
    }
}

void smf_rgb_u8_to_luma_window(const ArrayView& src, int64_t y0, int64_t x0, int64_t h, int64_t w,
                               const ArrayView& dst) {
    if (src.itemsize != 1 || dst.itemsize != 4 || !dst.is_float) {
        throw std::invalid_argument("luma kernel needs a uint8 source and float32 plane");
    }
    const int64_t s0 = src.stride[0], s1 = src.stride[1], s2 = src.stride[2];
    for (int64_t dy = 0; dy < h; ++dy) {
        const int64_t sy = y0 + dy;
        float* drow = static_cast<float*>(dst.data) + dy * dst.stride[0];
        for (int64_t dx = 0; dx < w; ++dx) {
            const int64_t soff = sy * s0 + (x0 + dx) * s1;
            drow[dx * dst.stride[1]] = bt601_u8_luma(
                static_cast<const uint8_t*>(src.data)[soff],
                static_cast<const uint8_t*>(src.data)[soff + s2],
                static_cast<const uint8_t*>(src.data)[soff + 2 * s2]);
        }
    }
}

void smf_rgb_u8_to_luma_indexed(const ArrayView& src, const ArrayView& rows, const ArrayView& cols,
                                const ArrayView& dst) {
    if (src.itemsize != 1 || dst.itemsize != 4 || !dst.is_float) {
        throw std::invalid_argument("luma kernel needs a uint8 source and float32 plane");
    }
    if (rows.ndim != 1 || cols.ndim != 1) {
        throw std::invalid_argument("luma index arrays must be 1-D");
    }
    const int64_t n_rows = rows.shape[0], n_cols = cols.shape[0];
    for (int64_t dy = 0; dy < n_rows; ++dy) {
        const int64_t sy = read_index(rows, dy);
        float* drow = static_cast<float*>(dst.data) + dy * dst.stride[0];
        for (int64_t dx = 0; dx < n_cols; ++dx) {
            const int64_t sx = read_index(cols, dx);
            const int64_t soff = sy * src.stride[0] + sx * src.stride[1];
            drow[dx * dst.stride[1]] = bt601_u8_luma(
                static_cast<const uint8_t*>(src.data)[soff],
                static_cast<const uint8_t*>(src.data)[soff + src.stride[2]],
                static_cast<const uint8_t*>(src.data)[soff + 2 * src.stride[2]]);
        }
    }
}

void smf_u8_to_luma_rows(const ArrayView& src, const ArrayView& dst,
                         int64_t y_start, int64_t y_stop, bool rgb) {
    if (src.itemsize != 1 || src.ndim != 3 || dst.itemsize != 4 || !dst.is_float) {
        throw std::invalid_argument("luma rows kernel needs a uint8 source and float32 plane");
    }
    const int64_t c0 = rgb ? 0 : 2, c2 = rgb ? 2 : 0;
    const int64_t s0 = src.stride[0], s1 = src.stride[1], s2 = src.stride[2];
    for (int64_t y = y_start; y < y_stop; ++y) {
        const int64_t yoff = y * s0;
        float* drow = static_cast<float*>(dst.data) + y * dst.stride[0];
        for (int64_t x = 0; x < src.shape[1]; ++x) {
            const int64_t soff = yoff + x * s1;
            drow[x * dst.stride[1]] = bt601_u8_luma(
                static_cast<const uint8_t*>(src.data)[soff + c0 * s2],
                static_cast<const uint8_t*>(src.data)[soff + s2],
                static_cast<const uint8_t*>(src.data)[soff + c2 * s2]);
        }
    }
}

void smf_pack_rows_f32(const ArrayView& src, int64_t y_start, int64_t y_stop,
                       const ArrayView& dst, bool rgb, bool is_u16) {
    if (src.itemsize != 1 && src.itemsize != 2) {
        throw std::invalid_argument("pack rows source must be uint8 or uint16");
    }
    if (dst.itemsize != 4 || !dst.is_float) {
        throw std::invalid_argument("pack rows destination must be float32");
    }
    if (src.itemsize == 2) {
        pack_rows_typed<uint16_t>(src, y_start, y_stop, dst, rgb, is_u16);
    } else {
        pack_rows_typed<uint8_t>(src, y_start, y_stop, dst, rgb, is_u16);
    }
}

double sum_u16_2d_norm_f64(const ArrayView& arr, int64_t start, int64_t stop) {
    if ((arr.itemsize != 1 && arr.itemsize != 2) || arr.ndim < 2) {
        throw std::invalid_argument("sum kernel needs a uint8/uint16 array with at least 2 dims");
    }
    if (arr.itemsize == 2) {
        return sum_2d_norm_typed<uint16_t>(arr, start, stop);
    }
    return sum_2d_norm_typed<uint8_t>(arr, start, stop);
}

double sum_u16_3ch_norm_f64(const ArrayView& arr, int64_t start, int64_t stop) {
    if ((arr.itemsize != 1 && arr.itemsize != 2) || arr.ndim != 3) {
        throw std::invalid_argument("3-channel sum kernel needs a uint8/uint16 3-D array");
    }
    if (arr.itemsize == 2) {
        return sum_3ch_norm_typed<uint16_t>(arr, start, stop);
    }
    return sum_3ch_norm_typed<uint8_t>(arr, start, stop);
}

void apply_lut_bgr_rev_rows(const ArrayView& src, const ArrayView& lut, const ArrayView& dst,
                            int64_t start, int64_t stop) {
    if ((src.itemsize != 1 && src.itemsize != 2) || src.ndim != 3 || dst.itemsize != src.itemsize
            || lut.itemsize != src.itemsize || lut.ndim != 1) {
        throw std::invalid_argument("LUT kernels need matching uint8/uint16 buffers");
    }
    if (src.itemsize == 2) {
        apply_lut_bgr_rev_typed<uint16_t>(src, lut, dst, start, stop);
    } else {
        apply_lut_bgr_rev_typed<uint8_t>(src, lut, dst, start, stop);
    }
}

void apply_lut_exchange_red_blue_rows(const ArrayView& image, const ArrayView& lut,
                                      int64_t start, int64_t stop) {
    if ((image.itemsize != 1 && image.itemsize != 2) || image.ndim != 3 || lut.itemsize != image.itemsize
            || lut.ndim != 1) {
        throw std::invalid_argument("LUT kernels need matching uint8/uint16 buffers");
    }
    if (image.itemsize == 2) {
        apply_lut_exchange_typed<uint16_t>(image, lut, start, stop);
    } else {
        apply_lut_exchange_typed<uint8_t>(image, lut, start, stop);
    }
}

void apply_lut_bgra_rows(const ArrayView& src, const ArrayView& lut, const ArrayView& dst,
                         int64_t start, int64_t stop) {
    if ((src.itemsize != 1 && src.itemsize != 2) || src.ndim != 3 || dst.itemsize != src.itemsize
            || lut.itemsize != src.itemsize || lut.ndim != 1) {
        throw std::invalid_argument("LUT kernels need matching uint8/uint16 buffers");
    }
    if (src.itemsize == 2) {
        apply_lut_bgra_typed<uint16_t>(src, lut, dst, start, stop);
    } else {
        apply_lut_bgra_typed<uint8_t>(src, lut, dst, start, stop);
    }
}

namespace {

// Build one channel's exact _matched_strip code map: the exposure normalize
// order is pre-scale -> gain -> 0..255 clamp -> post-scale -> nearbyint ->
// destination clamp, while an RGBA alpha channel skips only gain and clamp.
template <typename T>
void build_matched_lut_row(T* row, int codes, float gain, bool alpha, bool is_u16) {
    const float pre = is_u16 ? static_cast<float>(255.0 / 65535.0) : 1.0f;
    const float post = is_u16 ? static_cast<float>(65535.0 / 255.0) : 1.0f;
    const float int_max = is_u16 ? 65535.0f : 255.0f;
    for (int code = 0; code < codes; ++code) {
        float v = static_cast<float>(code);
        if (pre != 1.0f) v *= pre;
        if (!alpha) {
            v *= gain;
            v = std::clamp(v, 0.0f, 255.0f);
        }
        if (post != 1.0f) v *= post;
        v = std::nearbyintf(v);
        row[code] = static_cast<T>(std::clamp(v, 0.0f, int_max));
    }
}

template <typename T>
void apply_matched_lut_rows(const ArrayView& src, const ArrayView& dst,
                            int64_t start, int64_t stop, const T* lut,
                            int64_t codes, int64_t channels, bool shared) {
    const int64_t width = src.shape[1];
    const int64_t row_elems = width * channels;
    const auto* sbase = static_cast<const T*>(src.data);
    auto* dbase = static_cast<T*>(dst.data);
    for (int64_t y = start; y < stop; ++y) {
        const T* sr = sbase + y * src.stride[0];
        T* dr = dbase + y * dst.stride[0];
        if (shared) {
            for (int64_t i = 0; i < row_elems; ++i) {
                dr[i] = lut[static_cast<size_t>(sr[i])];
            }
        } else if (channels == 3) {
            const T* l0 = lut;
            const T* l1 = lut + codes;
            const T* l2 = lut + 2 * codes;
            for (int64_t x = 0; x < width; ++x) {
                const int64_t off = x * 3;
                dr[off] = l0[static_cast<size_t>(sr[off])];
                dr[off + 1] = l1[static_cast<size_t>(sr[off + 1])];
                dr[off + 2] = l2[static_cast<size_t>(sr[off + 2])];
            }
        } else {
            const T* l0 = lut;
            const T* l1 = lut + codes;
            const T* l2 = lut + 2 * codes;
            const T* la = lut + 3 * codes;
            for (int64_t x = 0; x < width; ++x) {
                const int64_t off = x * 4;
                dr[off] = l0[static_cast<size_t>(sr[off])];
                dr[off + 1] = l1[static_cast<size_t>(sr[off + 1])];
                dr[off + 2] = l2[static_cast<size_t>(sr[off + 2])];
                dr[off + 3] = la[static_cast<size_t>(sr[off + 3])];
            }
        }
    }
}

template <typename T>
void matched_lut_rows(const ArrayView& src, const ArrayView& dst,
                      int64_t start, int64_t stop, float g0, float g1, float g2) {
    const int64_t channels = src.ndim == 2 ? 1 : src.shape[2];
    const bool is_u16 = src.itemsize == 2;
    const int codes = is_u16 ? 65536 : 256;
    const bool same_gain = (g0 == g1 && g1 == g2);
    const bool shared = channels == 1 || (channels == 3 && same_gain);
    const int64_t rows = channels == 4 ? 4 : (shared ? 1 : channels);
    std::vector<T> lut(static_cast<size_t>(rows * codes));
    T* base = lut.data();
    build_matched_lut_row(base, codes, g0, false, is_u16);
    if (channels == 3 && !shared) {
        build_matched_lut_row(base + codes, codes, g1, false, is_u16);
        build_matched_lut_row(base + 2 * codes, codes, g2, false, is_u16);
    } else if (channels == 4) {
        if (same_gain) {
            std::memcpy(base + codes, base, static_cast<size_t>(codes) * sizeof(T));
            std::memcpy(base + 2 * codes, base, static_cast<size_t>(codes) * sizeof(T));
        } else {
            build_matched_lut_row(base + codes, codes, g1, false, is_u16);
            build_matched_lut_row(base + 2 * codes, codes, g2, false, is_u16);
        }
        build_matched_lut_row(base + 3 * codes, codes, 0.0f, true, is_u16);
    }
    apply_matched_lut_rows<T>(src, dst, start, stop, base, codes, channels, shared);
}

bool packed_rows(const ArrayView& v, int64_t channels) {
    return v.ndim == 2 ? v.stride[1] == 1
                       : (v.stride[2] == 1 && v.stride[1] == channels);
}

}  // namespace

void exposure_matched_rows(const ArrayView& src, const ArrayView& dst,
                           int64_t start, int64_t stop, float g0, float g1, float g2) {
    if ((src.ndim != 2 && src.ndim != 3) || dst.ndim != src.ndim) {
        throw std::invalid_argument("exposure matched rows need matching 2D/3D arrays");
    }
    for (int i = 0; i < src.ndim; ++i) {
        if (src.shape[i] != dst.shape[i]) {
            throw std::invalid_argument("exposure matched rows need matching shapes");
        }
    }
    if (src.itemsize != dst.itemsize || src.is_float != dst.is_float
            || src.is_signed != dst.is_signed) {
        throw std::invalid_argument("exposure matched rows need matching dtypes");
    }
    const int64_t height = src.shape[0];
    if (start < 0 || stop < start || stop > height) {
        throw std::invalid_argument("exposure matched row range is outside the source height");
    }
    const int64_t channels = src.ndim == 2 ? 1 : src.shape[2];
    if (channels <= 0) {
        throw std::invalid_argument("exposure matched rows need positive channels");
    }
    if (!packed_rows(src, channels) || !packed_rows(dst, channels)) {
        throw std::invalid_argument("exposure matched rows need packed row layouts");
    }
    if (height == 0 || src.shape[1] == 0 || start == stop) {
        return;
    }
    if (src.is_float) {
        if (src.itemsize != 4) {
            throw std::invalid_argument("float exposure matched rows need float32");
        }
        const int64_t row_elems = src.shape[1] * channels;
        const bool keep_alpha = (src.ndim == 3 && channels == 4);
        const bool use_simd = !keep_alpha && simd::use_simd() && row_elems >= 8;
        const auto* sbase = static_cast<const float*>(src.data);
        auto* dbase = static_cast<float*>(dst.data);
        for (int64_t y = start; y < stop; ++y) {
            const float* sr = sbase + y * src.stride[0];
            float* dr = dbase + y * dst.stride[0];
            if (use_simd) {
                simd::exposure_gain_f32_row_avx2(sr, dr, row_elems, g0, 255.0f);
            } else if (!keep_alpha) {
                for (int64_t i = 0; i < row_elems; ++i) {
                    dr[i] = std::clamp(sr[i] * g0, 0.0f, 255.0f);
                }
            } else {
                for (int64_t x = 0; x < src.shape[1]; ++x) {
                    const int64_t off = x * 4;
                    dr[off] = std::clamp(sr[off] * g0, 0.0f, 255.0f);
                    dr[off + 1] = std::clamp(sr[off + 1] * g0, 0.0f, 255.0f);
                    dr[off + 2] = std::clamp(sr[off + 2] * g0, 0.0f, 255.0f);
                    dr[off + 3] = sr[off + 3];
                }
            }
        }
        return;
    }
    if (src.is_signed || (src.itemsize != 1 && src.itemsize != 2)
            || (channels != 1 && channels != 3 && channels != 4)) {
        throw std::invalid_argument("integer exposure matched rows need u8/u16 1/3/4 channels");
    }
    if (src.itemsize == 2) {
        matched_lut_rows<uint16_t>(src, dst, start, stop, g0, g1, g2);
    } else {
        matched_lut_rows<uint8_t>(src, dst, start, stop, g0, g1, g2);
    }
}

void u16_bgr_rev_to_display_u8(const ArrayView& src, const ArrayView& dst,
                               int64_t start, int64_t stop) {
    if (src.itemsize != 2 || dst.itemsize != 1 || src.ndim != 3) {
        throw std::invalid_argument("display kernel needs a uint16 source and uint8 destination");
    }
    const uint16_t* base = static_cast<const uint16_t*>(src.data);
    const int64_t s0 = src.stride[0], s1 = src.stride[1], s2 = src.stride[2];
    const int64_t ds1 = dst.stride[1], ds2 = dst.stride[2];
    for (int64_t y = start; y < stop; ++y) {
        const int64_t yoff = y * s0;
        uint8_t* drow = static_cast<uint8_t*>(dst.data) + y * dst.stride[0];
        for (int64_t x = 0; x < src.shape[1]; ++x) {
            const int64_t soff = yoff + x * s1;
            for (int64_t pair = 0; pair < 3; ++pair) {
                const int64_t src_c = 2 - pair;
                const uint32_t v = static_cast<uint32_t>(base[soff + src_c * s2]) + 128u;
                drow[x * ds1 + pair * ds2] = static_cast<uint8_t>(v / 257u);
            }
        }
    }
}

namespace {

// StackMFF V2 index-strip read: int32 or int64 elements at a flat offset.
int64_t read_strip_index(const ArrayView& v, int64_t off) {
    if (v.itemsize == 4) {
        return static_cast<const int32_t*>(v.data)[static_cast<size_t>(off)];
    }
    if (v.itemsize == 8 && v.is_signed) {
        return static_cast<const int64_t*>(v.data)[static_cast<size_t>(off)];
    }
    throw std::invalid_argument("index strips must be int32 or int64");
}

template <typename SrcT>
void v2_scatter_f32_typed(const ArrayView& src, const ArrayView& idx, int64_t layer,
                          const ArrayView& out, bool is_rgb, double gain, double clamp_max) {
    // Mirror _read_bgr_f32/_write_bgr_f32: an RGB source reads (2, 1, 0),
    // uint16 scales by float(255/65535), and gain != 1.0 clamps every
    // channel to [0, clamp_max] with NaN passing through.
    const int64_t c0 = is_rgb ? 2 : 0, c2 = is_rgb ? 0 : 2;
    const float g32 = static_cast<float>(gain);
    const bool has_gain = gain != 1.0;
    const float top = static_cast<float>(clamp_max);
    const int64_t h = idx.shape[0], w = idx.shape[1];
    const int64_t is0 = idx.stride[0], is1 = idx.stride[1];
    const int64_t ds2 = out.stride[2];
    for (int64_t y = 0; y < h; ++y) {
        for (int64_t x = 0; x < w; ++x) {
            if (read_strip_index(idx, y * is0 + x * is1) != layer) {
                continue;
            }
            const float b = read_pack_sample<SrcT>(src, y, x, c0, std::is_same_v<SrcT, uint16_t>);
            const float g = read_pack_sample<SrcT>(src, y, x, 1, std::is_same_v<SrcT, uint16_t>);
            const float r = read_pack_sample<SrcT>(src, y, x, c2, std::is_same_v<SrcT, uint16_t>);
            float* drow = static_cast<float*>(out.data) + element_offset(out, y, x, 0);
            drow[0] = write_channel(b, g32, top, has_gain);
            drow[ds2] = write_channel(g, g32, top, has_gain);
            drow[2 * ds2] = write_channel(r, g32, top, has_gain);
        }
    }
}

void v2_scatter_u8(const ArrayView& src, const ArrayView& idx, int64_t layer,
                   const ArrayView& out, bool is_rgb) {
    // The uint8 destination is the plain channel swap of the uint8 source.
    const int64_t c0 = is_rgb ? 2 : 0, c2 = is_rgb ? 0 : 2;
    const int64_t h = idx.shape[0], w = idx.shape[1];
    const int64_t is0 = idx.stride[0], is1 = idx.stride[1];
    const int64_t ds2 = out.stride[2];
    for (int64_t y = 0; y < h; ++y) {
        for (int64_t x = 0; x < w; ++x) {
            if (read_strip_index(idx, y * is0 + x * is1) != layer) {
                continue;
            }
            uint8_t* drow = static_cast<uint8_t*>(out.data) + element_offset(out, y, x, 0);
            drow[0] = static_cast<const uint8_t*>(src.data)[element_offset(src, y, x, c0)];
            drow[ds2] = static_cast<const uint8_t*>(src.data)[element_offset(src, y, x, 1)];
            drow[2 * ds2] = static_cast<const uint8_t*>(src.data)[element_offset(src, y, x, c2)];
        }
    }
}

}  // namespace

void v2_weighted_sum_layers(const ArrayView& probs, int64_t p_start, int64_t p_stop,
                            const ArrayView& out) {
    if (probs.itemsize != 4 || !probs.is_float || probs.ndim != 2) {
        throw std::invalid_argument("weighted-sum probabilities must be a float32 2-D array");
    }
    if (out.itemsize != 4 || !out.is_float || out.ndim != 1) {
        throw std::invalid_argument("weighted-sum output must be a float32 1-D array");
    }
    if (p_start < 0 || p_stop < p_start || p_stop > probs.shape[1] || p_stop > out.shape[0]) {
        throw std::out_of_range("weighted-sum [p_start, p_stop) exceeds array bounds");
    }
    const int64_t n_layers = probs.shape[0];
    const float* pbase = static_cast<const float*>(probs.data);
    const int64_t ps0 = probs.stride[0], ps1 = probs.stride[1];
    float* obase = static_cast<float*>(out.data);
    const int64_t os = out.stride[0];
    // Accumulate in 1024-element blocks with layer n weighted by float32(n + 1);
    // layer 0 carries the exact weight 1.0.
    // /fp:strict and -ffp-contract=off keep the float32 order bit-exact.
    for (int64_t b0 = p_start; b0 < p_stop; b0 += 1024) {
        const int64_t b1 = std::min(p_stop, b0 + 1024);
        if (n_layers == 0) {
            for (int64_t i = b0; i < b1; ++i) {
                obase[i * os] = 0.0f;
            }
            continue;
        }
        for (int64_t i = b0; i < b1; ++i) {
            obase[i * os] = pbase[i * ps1];
        }
        for (int64_t n = 1; n < n_layers; ++n) {
            const float wn = static_cast<float>(n + 1);
            const float* prow = pbase + n * ps0;
            for (int64_t i = b0; i < b1; ++i) {
                obase[i * os] = obase[i * os] + prow[i * ps1] * wn;
            }
        }
    }
}

void v2_scatter_strip(const ArrayView& src, const ArrayView& idx, int64_t layer,
                      const ArrayView& out, bool is_rgb, double gain, double clamp_max) {
    if (src.ndim != 3 || (src.itemsize != 1 && src.itemsize != 2 && src.itemsize != 4)) {
        throw std::invalid_argument("scatter source must be a uint8/uint16/float32 3-channel array");
    }
    if (idx.ndim != 2 || (idx.itemsize != 4 && !(idx.itemsize == 8 && idx.is_signed))) {
        throw std::invalid_argument("scatter index strip must be an int32/int64 2-D array");
    }
    if (out.ndim != 3) {
        throw std::invalid_argument("scatter destination must be 3-D");
    }
    if (src.shape[0] < idx.shape[0] || src.shape[1] < idx.shape[1] || src.shape[2] < 3 ||
        out.shape[0] < idx.shape[0] || out.shape[1] < idx.shape[1] || out.shape[2] < 3) {
        throw std::out_of_range("scatter source/destination shape smaller than index strip");
    }
    if (out.itemsize == 1) {
        if (src.itemsize != 1) {
            throw std::invalid_argument("uint8 scatter needs a uint8 source");
        }
        v2_scatter_u8(src, idx, layer, out, is_rgb);
        return;
    }
    if (out.itemsize != 4 || !out.is_float) {
        throw std::invalid_argument("scatter destination must be uint8 or float32");
    }
    if (src.itemsize == 2) {
        v2_scatter_f32_typed<uint16_t>(src, idx, layer, out, is_rgb, gain, clamp_max);
    } else if (src.itemsize == 4) {
        v2_scatter_f32_typed<float>(src, idx, layer, out, is_rgb, gain, clamp_max);
    } else {
        v2_scatter_f32_typed<uint8_t>(src, idx, layer, out, is_rgb, gain, clamp_max);
    }
}

namespace {

template <typename T>
void median_filter_2d_nearest_typed(const ArrayView& src, const ArrayView& dst, int64_t ksize,
                                    int num_threads) {
    const int64_t h = src.shape[0], w = src.shape[1];
    if (h == 0 || w == 0) {
        return;
    }
    const int64_t ss0 = src.stride[0], ss1 = src.stride[1];
    const int64_t ds0 = dst.stride[0], ds1 = dst.stride[1];
    const T* sbase = static_cast<const T*>(src.data);
    T* dbase = static_cast<T*>(dst.data);
    if (ksize <= 1) {
        for (int64_t y = 0; y < h; ++y) {
            const T* srow = sbase + y * ss0;
            T* drow = dbase + y * ds0;
            for (int64_t x = 0; x < w; ++x) {
                drow[x * ds1] = srow[x * ss1];
            }
        }
        return;
    }
    const int64_t lo = -(ksize >> 1);
    const int64_t hi = lo + ksize - 1;
    const int64_t win_n = ksize * ksize;
    const int64_t mid = (win_n - 1) >> 1;
    const int64_t y_lo = -lo;
    const int64_t y_hi = h - hi;
    const int64_t x_lo = -lo;
    const int64_t x_hi = w - hi;
    const auto clamp_i = [](int64_t i, int64_t n) { return i < 0 ? 0 : (i >= n ? n - 1 : i); };
    const int eff_threads = (h * w >= 16384) ? num_threads : 1;
    const int64_t band = std::max<int64_t>(16, (h + 15) / 16);

    openfocus::parallel_bands(h, band, eff_threads, [&](int64_t y_start, int64_t y_stop) {
        std::vector<T> buf(static_cast<size_t>(win_n));
        std::vector<const T*> row_ptrs(static_cast<size_t>(ksize));
        T* b = buf.data();
        for (int64_t y = y_start; y < y_stop; ++y) {
            const bool interior_y = (y_lo <= y) && (y < y_hi);
            for (int64_t dy = lo; dy <= hi; ++dy) {
                const int64_t yy = interior_y ? (y + dy) : clamp_i(y + dy, h);
                row_ptrs[static_cast<size_t>(dy - lo)] = sbase + yy * ss0;
            }
            T* drow = dbase + y * ds0;
            for (int64_t x = 0; x < w; ++x) {
                const T center = sbase[y * ss0 + x * ss1];
                const bool interior = interior_y && (x_lo <= x) && (x < x_hi);
                bool uniform = true;
                int64_t pos = 0;
                if (interior) {
                    for (int64_t dy = 0; dy < ksize; ++dy) {
                        const T* srow = row_ptrs[static_cast<size_t>(dy)];
                        for (int64_t dx = lo; dx <= hi; ++dx) {
                            const T v = srow[(x + dx) * ss1];
                            uniform = uniform && (v == center);
                            b[static_cast<size_t>(pos++)] = v;
                        }
                    }
                } else {
                    for (int64_t dy = 0; dy < ksize; ++dy) {
                        const T* srow = row_ptrs[static_cast<size_t>(dy)];
                        for (int64_t dx = lo; dx <= hi; ++dx) {
                            const T v = srow[clamp_i(x + dx, w) * ss1];
                            uniform = uniform && (v == center);
                            b[static_cast<size_t>(pos++)] = v;
                        }
                    }
                }
                if (uniform) {
                    drow[x * ds1] = center;
                } else if constexpr (std::is_floating_point_v<T>) {
                    std::nth_element(b, b + mid, b + win_n, [](T a, T c) {
                        return (std::isnan(c) && !std::isnan(a)) || (a < c);
                    });
                    drow[x * ds1] = b[mid];
                } else {
                    std::nth_element(b, b + mid, b + win_n);
                    drow[x * ds1] = b[mid];
                }
            }
        }
    });
}

template <typename T>
void maximum_filter_3x3_reflect_typed(const ArrayView& src, const ArrayView& dst, int num_threads) {
    const int64_t h = src.shape[0], w = src.shape[1];
    if (h == 0 || w == 0) {
        return;
    }
    const int64_t ss0 = src.stride[0], ss1 = src.stride[1];
    const int64_t ds0 = dst.stride[0], ds1 = dst.stride[1];
    const T* sbase = static_cast<const T*>(src.data);
    T* dbase = static_cast<T*>(dst.data);
    std::vector<T> hmax(static_cast<size_t>(h * w));
    T* hbase = hmax.data();
    const int eff_threads = (h * w >= 32768) ? num_threads : 1;
    const int64_t band = std::max<int64_t>(32, (h + 15) / 16);

    openfocus::parallel_bands(h, band, eff_threads, [&](int64_t y0, int64_t y1) {
        for (int64_t y = y0; y < y1; ++y) {
            const T* srow = sbase + y * ss0;
            T* hrow = hbase + y * w;
            if (w == 1) {
                hrow[0] = srow[0];
                continue;
            }
            hrow[0] = std::max(srow[0], srow[ss1]);
            for (int64_t x = 1; x < w - 1; ++x) {
                const T a = srow[(x - 1) * ss1];
                const T b = srow[x * ss1];
                const T c = srow[(x + 1) * ss1];
                hrow[x] = std::max(a, std::max(b, c));
            }
            hrow[w - 1] = std::max(srow[(w - 2) * ss1], srow[(w - 1) * ss1]);
        }
    });

    openfocus::parallel_bands(h, band, eff_threads, [&](int64_t y0, int64_t y1) {
        for (int64_t y = y0; y < y1; ++y) {
            const T* r0 = hbase + (y > 0 ? y - 1 : 0) * w;
            const T* r1 = hbase + y * w;
            const T* r2 = hbase + (y + 1 < h ? y + 1 : h - 1) * w;
            T* drow = dbase + y * ds0;
            for (int64_t x = 0; x < w; ++x) {
                drow[x * ds1] = std::max(r0[x], std::max(r1[x], r2[x]));
            }
        }
    });
}

}  // namespace

void median_filter_2d_nearest(const ArrayView& src, const ArrayView& dst, int64_t ksize,
                              int num_threads) {
    if (src.ndim != 2 || dst.ndim != 2) {
        throw std::invalid_argument("median_filter_2d_nearest requires 2-D arrays");
    }
    if (src.shape[0] != dst.shape[0] || src.shape[1] != dst.shape[1]) {
        throw std::invalid_argument("median_filter_2d_nearest buffers must share one shape");
    }
    if (src.itemsize != dst.itemsize || src.is_float != dst.is_float || src.is_signed != dst.is_signed) {
        throw std::invalid_argument("median_filter_2d_nearest buffers must share one dtype");
    }
    if (src.is_float) {
        if (src.itemsize == 4) {
            median_filter_2d_nearest_typed<float>(src, dst, ksize, num_threads);
        } else if (src.itemsize == 8) {
            median_filter_2d_nearest_typed<double>(src, dst, ksize, num_threads);
        } else {
            throw std::invalid_argument("unsupported float dtype for median_filter_2d_nearest");
        }
    } else if (src.is_signed) {
        if (src.itemsize == 4) {
            median_filter_2d_nearest_typed<int32_t>(src, dst, ksize, num_threads);
        } else if (src.itemsize == 8) {
            median_filter_2d_nearest_typed<int64_t>(src, dst, ksize, num_threads);
        } else {
            throw std::invalid_argument("unsupported signed dtype for median_filter_2d_nearest");
        }
    } else {
        if (src.itemsize == 1) {
            median_filter_2d_nearest_typed<uint8_t>(src, dst, ksize, num_threads);
        } else if (src.itemsize == 2) {
            median_filter_2d_nearest_typed<uint16_t>(src, dst, ksize, num_threads);
        } else {
            throw std::invalid_argument("unsupported unsigned dtype for median_filter_2d_nearest");
        }
    }
}

void maximum_filter_3x3_reflect(const ArrayView& src, const ArrayView& dst, int num_threads) {
    if (src.ndim != 2 || dst.ndim != 2 || !src.is_float || !dst.is_float || src.itemsize != dst.itemsize) {
        throw std::invalid_argument("maximum_filter_3x3_reflect requires matching 2-D float arrays");
    }
    if (src.shape[0] != dst.shape[0] || src.shape[1] != dst.shape[1]) {
        throw std::invalid_argument("maximum_filter_3x3_reflect buffers must share one shape");
    }
    if (src.itemsize == 4) {
        maximum_filter_3x3_reflect_typed<float>(src, dst, num_threads);
    } else if (src.itemsize == 8) {
        maximum_filter_3x3_reflect_typed<double>(src, dst, num_threads);
    } else {
        throw std::invalid_argument("unsupported float dtype for maximum_filter_3x3_reflect");
    }
}

namespace {

void box_blur_5x5_pass(const float* src, float* tmp, float* dst, int32_t h, int32_t w) {
    // Horizontal 5-tap reflect-clamped average
    for (int32_t y = 0; y < h; ++y) {
        const float* srow = src + static_cast<size_t>(y) * static_cast<size_t>(w);
        float* trow = tmp + static_cast<size_t>(y) * static_cast<size_t>(w);
        for (int32_t x = 0; x < w; ++x) {
            float acc = 0.0f;
            for (int32_t d = -2; d <= 2; ++d) {
                int32_t xx = x + d;
                if (xx < 0) xx = 0;
                else if (xx >= w) xx = w - 1;
                acc += srow[xx];
            }
            trow[x] = acc * 0.2f;
        }
    }
    // Vertical 5-tap reflect-clamped average
    for (int32_t y = 0; y < h; ++y) {
        float* drow = dst + static_cast<size_t>(y) * static_cast<size_t>(w);
        int32_t r0 = y - 2 < 0 ? 0 : y - 2;
        int32_t r1 = y - 1 < 0 ? 0 : y - 1;
        int32_t r2 = y;
        int32_t r3 = y + 1 >= h ? h - 1 : y + 1;
        int32_t r4 = y + 2 >= h ? h - 1 : y + 2;
        const float* p0 = tmp + static_cast<size_t>(r0) * static_cast<size_t>(w);
        const float* p1 = tmp + static_cast<size_t>(r1) * static_cast<size_t>(w);
        const float* p2 = tmp + static_cast<size_t>(r2) * static_cast<size_t>(w);
        const float* p3 = tmp + static_cast<size_t>(r3) * static_cast<size_t>(w);
        const float* p4 = tmp + static_cast<size_t>(r4) * static_cast<size_t>(w);
        for (int32_t x = 0; x < w; ++x) {
            drow[x] = (p0[x] + p1[x] + p2[x] + p3[x] + p4[x]) * 0.2f;
        }
    }
}

}  // namespace

float stack_motion_score(const uint8_t* frames, int32_t count, int32_t height, int32_t width) {
    if (frames == nullptr || count < 2 || height <= 0 || width <= 0) {
        return 0.0f;
    }
    const size_t n = static_cast<size_t>(height) * static_cast<size_t>(width);
    std::vector<float> normed(static_cast<size_t>(count) * n);
    std::vector<float> buf_a(n);
    std::vector<float> buf_b(n);
    std::vector<float> tmp(n);

    for (int32_t i = 0; i < count; ++i) {
        const uint8_t* src = frames + static_cast<size_t>(i) * n;
        for (size_t p = 0; p < n; ++p) {
            buf_a[p] = static_cast<float>(src[p]);
        }
        // Two 5x5 box passes approximate sigma ~ 2.0-2.5 Gaussian low-pass blur,
        // suppressing Z-defocus edge changes while keeping object motion shifts.
        box_blur_5x5_pass(buf_a.data(), tmp.data(), buf_b.data(), height, width);
        box_blur_5x5_pass(buf_b.data(), tmp.data(), buf_a.data(), height, width);

        double sum = 0.0;
        for (size_t p = 0; p < n; ++p) {
            sum += static_cast<double>(buf_a[p]);
        }
        const double mean = sum / static_cast<double>(n);
        double var_sum = 0.0;
        for (size_t p = 0; p < n; ++p) {
            const double d = static_cast<double>(buf_a[p]) - mean;
            var_sum += d * d;
        }
        const double std_dev = std::sqrt(var_sum / static_cast<double>(n));
        float* dst = normed.data() + static_cast<size_t>(i) * n;
        if (std_dev < 1e-3) {
            std::fill(dst, dst + n, 0.0f);
        } else {
            const float inv_std = static_cast<float>(1.0 / std_dev);
            const float fmean = static_cast<float>(mean);
            for (size_t p = 0; p < n; ++p) {
                dst[p] = (buf_a[p] - fmean) * inv_std;
            }
        }
    }

    std::vector<std::pair<int32_t, int32_t>> pairs;
    pairs.reserve(static_cast<size_t>(count));
    for (int32_t i = 0; i + 1 < count; ++i) {
        pairs.emplace_back(i, i + 1);
    }
    if (count >= 3) {
        pairs.emplace_back(0, count - 1);
    }

    const size_t p95_idx = (n > 1) ? static_cast<size_t>(0.95 * static_cast<double>(n - 1)) : 0;
    float max_ncc_diff = 0.0f;
    float max_p95_diff = 0.0f;
    for (const auto& pr : pairs) {
        const float* a = normed.data() + static_cast<size_t>(pr.first) * n;
        const float* b = normed.data() + static_cast<size_t>(pr.second) * n;
        double dot = 0.0;
        for (size_t p = 0; p < n; ++p) {
            dot += static_cast<double>(a[p]) * static_cast<double>(b[p]);
            tmp[p] = std::fabs(a[p] - b[p]);
        }
        const float ncc = static_cast<float>(dot / static_cast<double>(n));
        const float ncc_diff = ncc < 1.0f ? (1.0f - ncc) : 0.0f;
        if (ncc_diff > max_ncc_diff) {
            max_ncc_diff = ncc_diff;
        }
        std::nth_element(tmp.begin(), tmp.begin() + static_cast<ptrdiff_t>(p95_idx), tmp.end());
        if (tmp[p95_idx] > max_p95_diff) {
            max_p95_diff = tmp[p95_idx];
        }
    }

    const float raw = 0.55f * max_ncc_diff + 0.45f * (max_p95_diff / 3.0f);
    const float score = raw * 100.0f;
    if (score < 0.0f) return 0.0f;
    if (score > 100.0f) return 100.0f;
    return score;
}

namespace {

inline int64_t convolve_map_index(int64_t idx, int64_t n, int32_t border_mode) {
    if (idx >= 0 && idx < n) return idx;
    if (border_mode == 0) {
        return idx < 0 ? 0 : n - 1;
    }
    if (n == 1) return 0;
    if (border_mode == 1) {
        const int64_t period = 2 * n;
        int64_t r = idx % period;
        if (r < 0) r += period;
        return (r < n) ? r : (period - 1 - r);
    }
    const int64_t period = 2 * (n - 1);
    int64_t r = idx % period;
    if (r < 0) r += period;
    return (r < n) ? r : (period - r);
}

template <typename T>
T convolve_cast_output(double v) {
    if constexpr (std::is_integral_v<T>) {
        const double max_val = static_cast<double>(std::numeric_limits<T>::max());
        if (v >= 0.0 && v <= max_val) {
            return static_cast<T>(v);
        }
        const double period = max_val + 1.0;
        double r = std::fmod(std::trunc(v), period);
        if (r < 0.0) r += period;
        if (!(r >= 0.0)) r = 0.0;
        return static_cast<T>(r);
    } else {
        return static_cast<T>(v);
    }
}

template <typename T>
void convolve_2d_typed(const void* src_v, void* dst_v, int32_t height, int32_t width,
                       const double* kernel, int32_t kh, int32_t kw,
                       int32_t border_mode, int num_threads) {
    const T* src = static_cast<const T*>(src_v);
    T* dst = static_cast<T*>(dst_v);
    const int32_t py0 = kh >> 1;
    const int32_t px0 = kw >> 1;
    const size_t kernel_n = static_cast<size_t>(kh) * static_cast<size_t>(kw);
    std::vector<double> kf(kernel_n);
    for (int32_t i = 0; i < kh; ++i) {
        const int64_t src_row = static_cast<int64_t>(kh - 1 - i) * kw;
        for (int32_t j = 0; j < kw; ++j) {
            kf[static_cast<size_t>(i) * static_cast<size_t>(kw) + static_cast<size_t>(j)] =
                kernel[static_cast<size_t>(src_row + (kw - 1 - j))];
        }
    }
    const int64_t h64 = height, w64 = width;
    const int eff_threads = (h64 * w64 >= 16384) ? num_threads : 1;
    const int64_t band = std::max<int64_t>(16, (h64 + 15) / 16);
    openfocus::parallel_bands(h64, band, eff_threads, [&](int64_t y_start, int64_t y_stop) {
        std::vector<const T*> row_ptrs(static_cast<size_t>(kh));
        std::vector<T> zero_row(static_cast<size_t>(width), static_cast<T>(0));
        for (int64_t y = y_start; y < y_stop; ++y) {
            for (int32_t i = 0; i < kh; ++i) {
                const int64_t sy = y + i - py0;
                if (border_mode == 3) {
                    row_ptrs[static_cast<size_t>(i)] =
                        (sy >= 0 && sy < h64)
                            ? (src + static_cast<size_t>(sy) * static_cast<size_t>(width))
                            : zero_row.data();
                } else {
                    const int64_t my = convolve_map_index(sy, h64, border_mode);
                    row_ptrs[static_cast<size_t>(i)] =
                        src + static_cast<size_t>(my) * static_cast<size_t>(width);
                }
            }
            T* drow = dst + static_cast<size_t>(y) * static_cast<size_t>(width);
            const int64_t x_lo = px0;
            const int64_t x_hi = w64 - (kw - 1 - px0);
            for (int64_t x = 0; x < w64; ++x) {
                double acc = 0.0;
                const bool interior_x = (x >= x_lo) && (x < x_hi);
                if (interior_x) {
                    for (int32_t i = 0; i < kh; ++i) {
                        const T* row = row_ptrs[static_cast<size_t>(i)];
                        const double* krow = kf.data() + static_cast<size_t>(i) * static_cast<size_t>(kw);
                        const T* base = row + (x - px0);
                        for (int32_t j = 0; j < kw; ++j) {
                            acc += static_cast<double>(base[j]) * krow[j];
                        }
                    }
                } else {
                    for (int32_t i = 0; i < kh; ++i) {
                        const T* row = row_ptrs[static_cast<size_t>(i)];
                        const double* krow = kf.data() + static_cast<size_t>(i) * static_cast<size_t>(kw);
                        for (int32_t j = 0; j < kw; ++j) {
                            const int64_t sx = x + j - px0;
                            double sample = 0.0;
                            if (border_mode != 3 || (sx >= 0 && sx < w64)) {
                                const int64_t mx = (border_mode == 3)
                                    ? sx : convolve_map_index(sx, w64, border_mode);
                                sample = static_cast<double>(row[static_cast<size_t>(mx)]);
                            }
                            acc += sample * krow[j];
                        }
                    }
                }
                drow[x] = convolve_cast_output<T>(acc);
            }
        }
    });
}

}  // namespace

int32_t of_convolve_2d_cpp(const void* src, void* dst, int32_t height, int32_t width,
                           int32_t elem_kind, const double* kernel, int32_t kh, int32_t kw,
                           int32_t border_mode, int32_t num_threads) {
    if (src == nullptr || dst == nullptr || kernel == nullptr) {
        return -1;
    }
    if (height < 0 || width < 0 || kh <= 0 || kw <= 0
            || border_mode < 0 || border_mode > 3) {
        return -1;
    }
    if (height == 0 || width == 0) {
        return 0;
    }
    switch (elem_kind) {
        case 0:
            convolve_2d_typed<uint8_t>(src, dst, height, width, kernel, kh, kw, border_mode, num_threads);
            break;
        case 1:
            convolve_2d_typed<uint16_t>(src, dst, height, width, kernel, kh, kw, border_mode, num_threads);
            break;
        case 2:
            convolve_2d_typed<float>(src, dst, height, width, kernel, kh, kw, border_mode, num_threads);
            break;
        case 3:
            convolve_2d_typed<double>(src, dst, height, width, kernel, kh, kw, border_mode, num_threads);
            break;
        default:
            return -1;
    }
    return 0;
}

namespace {

inline void lsqr_sym_ortho(double a, double b, double& c, double& s, double& r) {
    if (b == 0.0) {
        c = (a >= 0.0) ? 1.0 : -1.0;
        s = 0.0;
        r = std::abs(a);
        return;
    }
    if (a == 0.0) {
        c = 0.0;
        s = (b >= 0.0) ? 1.0 : -1.0;
        r = std::abs(b);
        return;
    }
    if (std::abs(b) > std::abs(a)) {
        const double tau = a / b;
        s = std::copysign(1.0 / std::sqrt(1.0 + tau * tau), b);
        c = s * tau;
        r = b / s;
    } else {
        const double tau = b / a;
        c = std::copysign(1.0 / std::sqrt(1.0 + tau * tau), a);
        s = c * tau;
        r = a / c;
    }
}

inline double lsqr_norm(const double* values, int64_t count) {
    double sum = 0.0;
    for (int64_t i = 0; i < count; ++i) {
        sum += values[i] * values[i];
    }
    return std::sqrt(sum);
}

}  // namespace

LsqrResult of_sparse_lsqr_f64_cpp(const int64_t* rows, const int64_t* cols, const double* data,
                                  int64_t nnz, int64_t m, int64_t n, const double* b,
                                  double damp, double atol, double btol, double conlim,
                                  int32_t iter_lim, double* x_out) {
    if (nnz < 0 || m < 0 || n < 0) {
        throw std::invalid_argument("sparse LSQR requires non-negative dimensions");
    }
    if (nnz > 0) {
        if (rows == nullptr || cols == nullptr || data == nullptr) {
            throw std::invalid_argument("sparse LSQR triplets must not be null");
        }
        for (int64_t k = 0; k < nnz; ++k) {
            if (rows[k] < 0 || rows[k] >= m || cols[k] < 0 || cols[k] >= n) {
                throw std::invalid_argument("sparse LSQR index out of bounds");
            }
        }
    }
    if ((m > 0 && b == nullptr) || (n > 0 && x_out == nullptr)) {
        throw std::invalid_argument("sparse LSQR vectors must not be null");
    }

    std::vector<double> u(static_cast<size_t>(m));
    std::vector<double> v(static_cast<size_t>(n));
    std::vector<double> w(static_cast<size_t>(n));
    std::vector<double> dk(static_cast<size_t>(n));
    std::vector<double> mv_buf(static_cast<size_t>(std::max(m, n)));

    const auto matvec = [&](const double* src, double* dst) {
        std::fill(dst, dst + m, 0.0);
        for (int64_t k = 0; k < nnz; ++k) {
            dst[rows[k]] += data[k] * src[cols[k]];
        }
    };
    const auto rmatvec = [&](const double* src, double* dst) {
        std::fill(dst, dst + n, 0.0);
        for (int64_t k = 0; k < nnz; ++k) {
            dst[cols[k]] += data[k] * src[rows[k]];
        }
    };

    const double ctol = (conlim > 0.0) ? (1.0 / conlim) : 0.0;
    std::fill(x_out, x_out + n, 0.0);
    for (int64_t i = 0; i < m; ++i) {
        u[static_cast<size_t>(i)] = b[i];
    }
    const double bnorm = lsqr_norm(u.data(), m);
    double beta = bnorm;
    double alfa = 0.0;
    if (beta > 0.0) {
        for (int64_t i = 0; i < m; ++i) {
            u[static_cast<size_t>(i)] /= beta;
        }
        rmatvec(u.data(), mv_buf.data());
        for (int64_t i = 0; i < n; ++i) {
            v[static_cast<size_t>(i)] = mv_buf[static_cast<size_t>(i)];
        }
        alfa = lsqr_norm(v.data(), n);
    } else {
        std::fill(v.begin(), v.end(), 0.0);
    }
    if (alfa > 0.0) {
        for (int64_t i = 0; i < n; ++i) {
            v[static_cast<size_t>(i)] /= alfa;
        }
    }
    for (int64_t i = 0; i < n; ++i) {
        w[static_cast<size_t>(i)] = v[static_cast<size_t>(i)];
    }

    double rhobar = alfa;
    double phibar = beta;
    double anorm = 0.0, acond = 0.0, ddnorm = 0.0, xnorm = 0.0, xxnorm = 0.0, z = 0.0, res2 = 0.0;
    double cs2 = -1.0, sn2 = 0.0;
    double rnorm = alfa * beta;
    double arnorm = rnorm;
    double r1norm = rnorm;
    if (arnorm == 0.0) {
        return LsqrResult{0, 0, bnorm, bnorm, 0.0, 0.0, 0.0, 0.0};
    }

    int32_t istop = 0;
    int32_t itn = 0;
    const double dampsq = damp * damp;
    for (int32_t iteration = 1; iteration <= iter_lim; ++iteration) {
        itn = iteration;
        matvec(v.data(), mv_buf.data());
        for (int64_t i = 0; i < m; ++i) {
            u[static_cast<size_t>(i)] =
                mv_buf[static_cast<size_t>(i)] - alfa * u[static_cast<size_t>(i)];
        }
        beta = lsqr_norm(u.data(), m);
        if (beta > 0.0) {
            for (int64_t i = 0; i < m; ++i) {
                u[static_cast<size_t>(i)] /= beta;
            }
            anorm = std::sqrt(anorm * anorm + alfa * alfa + beta * beta + dampsq);
            rmatvec(u.data(), mv_buf.data());
            for (int64_t i = 0; i < n; ++i) {
                v[static_cast<size_t>(i)] =
                    mv_buf[static_cast<size_t>(i)] - beta * v[static_cast<size_t>(i)];
            }
            alfa = lsqr_norm(v.data(), n);
            if (alfa > 0.0) {
                for (int64_t i = 0; i < n; ++i) {
                    v[static_cast<size_t>(i)] /= alfa;
                }
            }
        }

        const double rhobar1 = std::hypot(rhobar, damp);
        const double cs1 = (rhobar1 > 0.0) ? (rhobar / rhobar1) : 1.0;
        const double sn1 = (rhobar1 > 0.0) ? (damp / rhobar1) : 0.0;
        const double psi = sn1 * phibar;
        phibar = cs1 * phibar;

        double cs = 0.0, sn = 0.0, rho = 0.0;
        lsqr_sym_ortho(rhobar1, beta, cs, sn, rho);
        const double theta = sn * alfa;
        rhobar = -cs * alfa;
        const double phi = cs * phibar;
        phibar = sn * phibar;
        const double tau = sn * phi;

        const double t1 = phi / rho;
        const double t2 = -theta / rho;
        for (int64_t i = 0; i < n; ++i) {
            const size_t idx = static_cast<size_t>(i);
            const double wi = w[idx];
            dk[idx] = wi / rho;
            x_out[idx] += t1 * wi;
            w[idx] = v[idx] + t2 * wi;
        }
        double dk_dot = 0.0;
        for (int64_t i = 0; i < n; ++i) {
            const double value = dk[static_cast<size_t>(i)];
            dk_dot += value * value;
        }
        ddnorm += dk_dot;

        const double delta = sn2 * rho;
        const double gambar = -cs2 * rho;
        const double rhs = phi - delta * z;
        const double zbar = (gambar != 0.0) ? (rhs / gambar) : 0.0;
        xnorm = std::sqrt(xxnorm + zbar * zbar);
        const double gamma = std::hypot(gambar, theta);
        cs2 = (gamma > 0.0) ? (gambar / gamma) : 1.0;
        sn2 = (gamma > 0.0) ? (theta / gamma) : 0.0;
        z = (gamma > 0.0) ? (rhs / gamma) : 0.0;
        xxnorm += z * z;

        acond = anorm * std::sqrt(ddnorm);
        const double res1 = phibar * phibar;
        res2 += psi * psi;  // the part of the residual that damping took out, over all steps
        rnorm = std::sqrt(res1 + res2);
        arnorm = alfa * std::abs(tau);

        const double r1sq = rnorm * rnorm - dampsq * xxnorm;
        r1norm = std::sqrt(std::max(0.0, r1sq));
        const double test1 = (bnorm > 0.0) ? (rnorm / bnorm) : 0.0;
        const double test2 = (anorm > 0.0 && rnorm > 0.0) ? (arnorm / (anorm * rnorm)) : 0.0;
        const double test3 = (acond > 0.0) ? (1.0 / acond) : 0.0;
        const double rtol = (bnorm > 0.0) ? (btol + atol * anorm * xnorm / bnorm) : btol;

        if (iteration >= iter_lim) istop = 7;
        if (1.0 + test3 <= 1.0) istop = 6;
        if (1.0 + test2 <= 1.0) istop = 5;
        if (1.0 + test1 <= 1.0) istop = 4;
        if (test3 <= ctol) istop = 3;
        if (test2 <= atol) istop = 2;
        if (test1 <= rtol) istop = 1;
        if (istop != 0) {
            break;
        }
    }
    return LsqrResult{istop, itn, r1norm, rnorm, anorm, acond, arnorm, xnorm};
}

}  // namespace openfocus::misc
