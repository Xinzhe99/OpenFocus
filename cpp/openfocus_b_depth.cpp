#include "openfocus_ab.hpp"
#include "openfocus_ab_internal.hpp"
#include "simd_dispatch.hpp"
#include "thread_pool.hpp"
#include "thread_scratch.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <vector>

namespace openfocus {
using namespace ab_detail;
namespace {

constexpr std::array<int64_t, 101> make_activity_reciprocals() {
    std::array<int64_t, 101> arr{};
    for (int i = 0; i < 101; ++i) {
        const int64_t d = 10 + i;
        arr[static_cast<size_t>(i)] = ((int64_t{1} << 32) + d - 1) / d;
    }
    return arr;
}

constexpr std::array<int64_t, 101> kActivityReciprocals = make_activity_reciprocals();

inline uint16_t normalized_diff_u16(int64_t value, int64_t mean) {
    const int64_t maximum = value > mean ? value : mean;
    const int64_t denom = (maximum * 100LL * int64_t{0x80008001LL}) >> 47;
    const int64_t num = 110LL * std::abs(value - mean);
    const int64_t res = (num * kActivityReciprocals[static_cast<size_t>(denom)]) >> 32;
    return static_cast<uint16_t>(res < 65535LL ? res : 65535LL);
}

inline int64_t reflect_idx(int64_t pos, int64_t len) {
    if (len <= 1) {
        return 0;
    }
    const int64_t period = 2 * (len - 1);
    int64_t p = pos % period;
    if (p < 0) {
        p += period;
    }
    return (p >= len) ? (period - p) : p;
}

inline uint16_t store_f32_code(float acc) {
    const float rounded = acc + 0.5f;
    if (rounded <= 0.0f) {
        return 0;
    }
    if (rounded >= 65535.0f) {
        return 65535;
    }
    return static_cast<uint16_t>(static_cast<int32_t>(rounded));
}

template <typename SrcT, typename DstT>
void merge_recip_packed_rows(
    const ArrayView& accumulator, const ArrayView& image,
    const uint16_t* depth, int64_t d_sy,
    int64_t base, int64_t step, int64_t start, int64_t stop, int32_t s32,
    bool src_packed, bool dst_packed, bool use_avx2_skip
) {
    const int64_t width = accumulator.shape[1];
    const uint64_t recip48 = ((uint64_t{1} << 48) + static_cast<uint64_t>(step) - 1u) / static_cast<uint64_t>(step);
    const int32_t base32 = static_cast<int32_t>(base);
    const int32_t step32 = static_cast<int32_t>(step);
    const int32_t neg_step = -step32;
    const SrcT* ib = static_cast<const SrcT*>(image.data);
    DstT* ab = static_cast<DstT*>(accumulator.data);
    const int64_t is1 = src_packed ? 3 : image.stride[1];
    const int64_t is2 = src_packed ? 1 : image.stride[2];
    const int64_t as1 = dst_packed ? 3 : accumulator.stride[1];
    const int64_t as2 = dst_packed ? 1 : accumulator.stride[2];

    for (int64_t y = start; y < stop; ++y) {
        const uint16_t* drow = depth + y * d_sy;
        const SrcT* irow = ib + y * image.stride[0];
        DstT* arow = ab + y * accumulator.stride[0];
        if (use_avx2_skip) {
            simd::merge_recip_packed_row_avx2(
                drow, irow, sizeof(SrcT) == 1, arow, sizeof(DstT) == 2,
                width, is1, is2, as1, as2, base32, step32, recip48, s32);
            continue;
        }
        for (int64_t x = 0; x < width; ++x) {
            const int32_t delta = static_cast<int32_t>(drow[x]) - base32;
            if (delta >= 0) {
                if (delta <= step32) {
                    const SrcT* sp = irow + x * is1;
                    DstT* dp = arow + x * as1;
                    if (src_packed && dst_packed) {
                        dp[0] = static_cast<DstT>(static_cast<int32_t>(sp[0]) * s32);
                        dp[1] = static_cast<DstT>(static_cast<int32_t>(sp[1]) * s32);
                        dp[2] = static_cast<DstT>(static_cast<int32_t>(sp[2]) * s32);
                    } else {
                        for (int64_t ch = 0; ch < 3; ++ch) {
                            dp[ch * as2] = static_cast<DstT>(static_cast<int32_t>(sp[ch * is2]) * s32);
                        }
                    }
                }
            } else if (delta > neg_step) {
                const int32_t w = 1024 - static_cast<int32_t>(
                    (static_cast<uint64_t>(-delta) << 10u) * recip48 >> 48u);
                if (w > 0) {
                    const int32_t iw = 1024 - w;
                    const SrcT* sp = irow + x * is1;
                    DstT* dp = arow + x * as1;
                    if (src_packed && dst_packed) {
                        dp[0] = static_cast<DstT>((static_cast<int32_t>(dp[0]) * iw + static_cast<int32_t>(sp[0]) * s32 * w) >> 10);
                        dp[1] = static_cast<DstT>((static_cast<int32_t>(dp[1]) * iw + static_cast<int32_t>(sp[1]) * s32 * w) >> 10);
                        dp[2] = static_cast<DstT>((static_cast<int32_t>(dp[2]) * iw + static_cast<int32_t>(sp[2]) * s32 * w) >> 10);
                    } else {
                        for (int64_t ch = 0; ch < 3; ++ch) {
                            const int32_t cur = static_cast<int32_t>(dp[ch * as2]);
                            const int32_t val = static_cast<int32_t>(sp[ch * is2]) * s32;
                            dp[ch * as2] = static_cast<DstT>((cur * iw + val * w) >> 10);
                        }
                    }
                }
            }
        }
    }
}

inline bool rows_are_packed(const ArrayView& v) {
    if (v.ndim == 2) {
        return v.stride[1] == 1;
    }
    return v.stride[2] == 1 && v.stride[1] == v.shape[2];
}

inline bool u16_plane_overlaps(
    const uint16_t* a, int64_t a_sy,
    const uint16_t* b, int64_t b_sy,
    int64_t rows, int64_t cols
) {
    if (rows <= 0 || cols <= 0 || a == nullptr || b == nullptr) {
        return false;
    }
    const auto low_ptr = [rows](const uint16_t* p, int64_t sy) -> const uint8_t* {
        const int64_t first_row = sy < 0 ? (rows - 1) : 0;
        return reinterpret_cast<const uint8_t*>(p + first_row * sy);
    };
    const auto span_bytes = [rows, cols](int64_t sy) -> uint64_t {
        const int64_t abs_sy = sy < 0 ? -sy : sy;
        return static_cast<uint64_t>((rows - 1) * abs_sy + cols) * sizeof(uint16_t);
    };
    return byte_ranges_overlap(low_ptr(a, a_sy), span_bytes(a_sy),
                               low_ptr(b, b_sy), span_bytes(b_sy));
}

template <typename SrcT, typename DstT>
void copy_scaled_rows_typed(const ArrayView& dst, const ArrayView& src,
                            int64_t start, int64_t stop, int64_t elems, uint32_t scale) {
    const SrcT* sb = static_cast<const SrcT*>(src.data);
    DstT* db = static_cast<DstT*>(dst.data);
    for (int64_t y = start; y < stop; ++y) {
        const SrcT* sr = sb + y * src.stride[0];
        DstT* dr = db + y * dst.stride[0];
        if (scale == 1u && sizeof(SrcT) == sizeof(DstT)) {
            std::memcpy(dr, sr, static_cast<size_t>(elems) * sizeof(DstT));
            continue;
        }
        for (int64_t i = 0; i < elems; ++i) {
            dr[i] = static_cast<DstT>(static_cast<uint32_t>(sr[i]) * scale);
        }
    }
}

bool copy_scaled_rows(const ArrayView& dst, const ArrayView& src,
                      int64_t start, int64_t stop, int64_t scale) {
    if (src.is_float || dst.is_float || src.ndim != dst.ndim
            || (src.itemsize != 1 && src.itemsize != 2)
            || (dst.itemsize != 2 && dst.itemsize != 4)
            || !rows_are_packed(src) || !rows_are_packed(dst)
            || src.shape[1] != dst.shape[1]
            || (src.ndim == 3 && src.shape[2] != dst.shape[2])) {
        return false;
    }
    const int64_t elems = dst.shape[1] * (dst.ndim == 3 ? dst.shape[2] : 1);
    if (start >= stop || elems <= 0) {
        return true;
    }
    const auto low_address = [start, stop](const ArrayView& v) {
        const int64_t y = v.stride[0] < 0 ? stop - 1 : start;
        return static_cast<const uint8_t*>(v.data) + y * v.stride[0] * v.itemsize;
    };
    const auto extent = [start, stop, elems](const ArrayView& v) {
        const int64_t sy = v.stride[0] < 0 ? -v.stride[0] : v.stride[0];
        return static_cast<uint64_t>(((stop - start - 1) * sy + elems) * v.itemsize);
    };
    if (byte_ranges_overlap(low_address(src), extent(src), low_address(dst), extent(dst))) {
        return false;
    }
    const uint32_t scale32 = static_cast<uint32_t>(scale);
    if (src.itemsize == 1 && dst.itemsize == 2) {
        copy_scaled_rows_typed<uint8_t, uint16_t>(dst, src, start, stop, elems, scale32);
    } else if (src.itemsize == 1) {
        copy_scaled_rows_typed<uint8_t, int32_t>(dst, src, start, stop, elems, scale32);
    } else if (dst.itemsize == 2) {
        copy_scaled_rows_typed<uint16_t, uint16_t>(dst, src, start, stop, elems, scale32);
    } else {
        copy_scaled_rows_typed<uint16_t, int32_t>(dst, src, start, stop, elems, scale32);
    }
    return true;
}

}

void of_depth_axis_iir_cpp(
    const uint16_t* src,
    int64_t src_sy,
    const uint16_t* guide,
    int64_t guide_sy,
    uint16_t* out,
    int64_t out_sy,
    int64_t h,
    int64_t w,
    uint32_t q,
    uint32_t t,
    uint32_t tm,
    uint32_t tl,
    int64_t count,
    int axis,
    int num_threads
) {
    if (h <= 0 || w <= 0) {
        return;
    }
    const int64_t cnt = std::max<int64_t>(1, std::min<int64_t>(count, axis == 0 ? h : w));
    const bool out_self_overlap = (h > 1) && (std::abs(out_sy) < w);
    const bool src_exact_inplace = (out == src && out_sy == src_sy && !out_self_overlap);
    const bool src_overlap = u16_plane_overlaps(out, out_sy, src, src_sy, h, w);
    const bool guide_overlap = (guide != nullptr)
                               && u16_plane_overlaps(out, out_sy, guide, guide_sy, h, w);
    const bool overlap_blocks_avx2 = out_self_overlap
                                     || (guide == nullptr ? (src_overlap && !src_exact_inplace)
                                                          : (src_overlap || guide_overlap));
    const bool allow_avx2 = simd::use_avx2() && !overlap_blocks_avx2;

    if (axis == 0) {
        const int64_t band = (guide == nullptr) ? 32 : 64;
        const int threads = (!overlap_blocks_avx2 && h * w >= 131072) ? num_threads : 1;
        openfocus::parallel_bands(w, band, threads, [&](int64_t left, int64_t right) {
            const int64_t cols = right - left;
            if (guide == nullptr) {
                if (allow_avx2 && cols >= 8) {
                    simd::depth_axis_iir_y_unguided_avx2(src, src_sy, out, out_sy, h, left, cols, cnt, q, t);
                    return;
                }
                const uint32_t t16 = t * 16u;
                auto& scratch = thread_scratch<OpenFocusRowScratch>();
                auto& first = scratch.depth_first_u16;
                auto& acc = scratch.depth_acc;
                const size_t first_sz = static_cast<size_t>(h) * cols;
                if (first.size() < first_sz) {
                    first.resize(first_sz);
                }
                acc.assign(static_cast<size_t>(cols), 0u);
                for (int64_t y = 0; y < cnt; ++y) {
                    const uint16_t* sr = src + y * src_sy + left;
                    for (int64_t c = 0; c < cols; ++c) {
                        acc[c] += static_cast<uint32_t>(sr[c]);
                    }
                }
                const uint32_t t_plus_q = t + q;
                for (int64_t c = 0; c < cols; ++c) {
                    const uint64_t init = ((static_cast<uint64_t>(acc[c]) << 4u) / static_cast<uint64_t>(cnt)) * t_plus_q;
                    acc[c] = static_cast<uint32_t>(init & 0xffffffffu);
                }
                for (int64_t y = 0; y < h; ++y) {
                    const uint16_t* sr = src + y * src_sy + left;
                    uint16_t* fr = first.data() + y * cols;
                    for (int64_t c = 0; c < cols; ++c) {
                        const uint32_t inn = static_cast<uint32_t>(sr[c]) * t16;
                        const uint32_t st = (acc[c] + 2048u + inn) >> 12u;
                        fr[c] = static_cast<uint16_t>((st + 4u) >> 4u);
                        acc[c] = st * q + inn;
                    }
                }
                const uint16_t* last_fr = first.data() + (h - 1) * cols;
                for (int64_t c = 0; c < cols; ++c) {
                    acc[c] = (static_cast<uint32_t>(last_fr[c]) << 4u) * t_plus_q;
                }
                for (int64_t y = h - 1; y >= 0; --y) {
                    const uint16_t* sr = src + y * src_sy + left;
                    const uint16_t* fr = first.data() + y * cols;
                    uint16_t* orow = out + y * out_sy + left;
                    for (int64_t c = 0; c < cols; ++c) {
                        const uint32_t inn = static_cast<uint32_t>(sr[c]) * t16;
                        const uint32_t st = (acc[c] + 2048u + inn) >> 12u;
                        orow[c] = static_cast<uint16_t>((((st + 3u) >> 4u) + 1u + static_cast<uint32_t>(fr[c])) >> 1u);
                        acc[c] = st * q + inn;
                    }
                }
            } else {
                if (allow_avx2 && cols >= 8) {
                    simd::depth_axis_iir_y_guided_avx2(src, src_sy, guide, guide_sy, out, out_sy, h, left, cols, cnt, tm, tl);
                    return;
                }
                std::vector<uint32_t> first(static_cast<size_t>(h) * cols);
                std::vector<uint32_t> acc(static_cast<size_t>(cols), 0u);
                for (int64_t y = 0; y < cnt; ++y) {
                    const uint16_t* sr = src + y * src_sy + left;
                    for (int64_t c = 0; c < cols; ++c) {
                        acc[c] += static_cast<uint32_t>(sr[c]);
                    }
                }
                for (int64_t c = 0; c < cols; ++c) {
                    acc[c] = static_cast<uint32_t>((static_cast<uint64_t>(acc[c]) << 4u) / static_cast<uint64_t>(cnt));
                }
                {
                    const uint16_t* sr0 = src + left;
                    const uint16_t* gr0 = guide + left;
                    uint32_t* fr0 = first.data();
                    for (int64_t c = 0; c < cols; ++c) {
                        const uint32_t v = sr0[c];
                        const uint32_t s = gr0[c];
                        const uint32_t amt = ((65536u - s) * tl + s * tm) >> 16u;
                        const uint32_t st = ((4096u - 2u * amt) * acc[c] + 2048u + (v + v) * (amt << 4u)) >> 12u;
                        acc[c] = st;
                        fr0[c] = (st + 4u) >> 4u;
                    }
                }
                for (int64_t y = 1; y < h; ++y) {
                    const uint16_t* sr = src + y * src_sy + left;
                    const uint16_t* pr = src + (y - 1) * src_sy + left;
                    const uint16_t* gr = guide + y * guide_sy + left;
                    uint32_t* fr = first.data() + y * cols;
                    for (int64_t c = 0; c < cols; ++c) {
                        const uint32_t v = sr[c];
                        const uint32_t p = pr[c];
                        const uint32_t s = gr[c];
                        const uint32_t amt = ((65536u - s) * tl + s * tm) >> 16u;
                        const uint32_t st = ((4096u - 2u * amt) * acc[c] + 2048u + (v + p) * (amt << 4u)) >> 12u;
                        acc[c] = st;
                        fr[c] = (st + 4u) >> 4u;
                    }
                }
                const uint32_t* last_fr = first.data() + (h - 1) * cols;
                for (int64_t c = 0; c < cols; ++c) {
                    acc[c] = last_fr[c] << 4u;
                }
                {
                    const int64_t yt = h - 1;
                    const uint16_t* sr = src + yt * src_sy + left;
                    const uint16_t* gr = guide + yt * guide_sy + left;
                    const uint32_t* fr = first.data() + yt * cols;
                    uint16_t* orow = out + yt * out_sy + left;
                    for (int64_t c = 0; c < cols; ++c) {
                        const uint32_t v = sr[c];
                        const uint32_t p = fr[c];
                        const uint32_t s = gr[c];
                        const uint32_t amt = ((65536u - s) * tl + s * tm) >> 16u;
                        const uint32_t st = ((4096u - 2u * amt) * acc[c] + 2048u + (v + p) * (amt << 4u)) >> 12u;
                        acc[c] = st;
                        orow[c] = static_cast<uint16_t>((((st + 3u) >> 4u) + 1u + p) >> 1u);
                    }
                }
                for (int64_t y = h - 2; y >= 0; --y) {
                    const uint16_t* sr = src + y * src_sy + left;
                    const uint16_t* pr = src + (y + 1) * src_sy + left;
                    const uint16_t* gr = guide + y * guide_sy + left;
                    const uint32_t* fr = first.data() + y * cols;
                    uint16_t* orow = out + y * out_sy + left;
                    for (int64_t c = 0; c < cols; ++c) {
                        const uint32_t v = sr[c];
                        const uint32_t p = pr[c];
                        const uint32_t s = gr[c];
                        const uint32_t amt = ((65536u - s) * tl + s * tm) >> 16u;
                        const uint32_t st = ((4096u - 2u * amt) * acc[c] + 2048u + (v + p) * (amt << 4u)) >> 12u;
                        acc[c] = st;
                        orow[c] = static_cast<uint16_t>((((st + 3u) >> 4u) + 1u + fr[c]) >> 1u);
                    }
                }
            }
        });
        return;
    }

    const int64_t row_band = 16;
    const int threads = (!overlap_blocks_avx2 && h * w >= 131072) ? num_threads : 1;
    openfocus::parallel_bands(h, row_band, threads, [&](int64_t start, int64_t stop) {
        if (guide == nullptr) {
            if (allow_avx2 && w >= 8 && (stop - start) >= 8) {
                simd::depth_axis_iir_x_unguided_avx2(src, src_sy, out, out_sy, start, stop, w, cnt, q, t);
                return;
            }
            const uint32_t t16 = t * 16u;
            const uint32_t t_plus_q = t + q;
            auto& first = thread_scratch<OpenFocusRowScratch>().depth_first_u16;
            if (first.size() < static_cast<size_t>(w)) {
                first.resize(static_cast<size_t>(w));
            }
            for (int64_t y = start; y < stop; ++y) {
                const uint16_t* sr = src + y * src_sy;
                uint16_t* orow = out + y * out_sy;
                uint64_t sum = 0;
                for (int64_t x = 0; x < cnt; ++x) {
                    sum += sr[x];
                }
                uint32_t acc = static_cast<uint32_t>((((sum << 4u) / static_cast<uint64_t>(cnt)) * t_plus_q) & 0xffffffffu);
                for (int64_t x = 0; x < w; ++x) {
                    const uint32_t inn = static_cast<uint32_t>(sr[x]) * t16;
                    const uint32_t st = (acc + 2048u + inn) >> 12u;
                    first[x] = static_cast<uint16_t>((st + 4u) >> 4u);
                    acc = st * q + inn;
                }
                acc = (static_cast<uint32_t>(first[w - 1]) << 4u) * t_plus_q;
                for (int64_t x = w - 1; x >= 0; --x) {
                    const uint32_t inn = static_cast<uint32_t>(sr[x]) * t16;
                    const uint32_t st = (acc + 2048u + inn) >> 12u;
                    orow[x] = static_cast<uint16_t>((((st + 3u) >> 4u) + 1u + static_cast<uint32_t>(first[x])) >> 1u);
                    acc = st * q + inn;
                }
            }
        } else {
            if (allow_avx2 && w >= 8 && (stop - start) >= 8) {
                simd::depth_axis_iir_x_guided_avx2(src, src_sy, guide, guide_sy, out, out_sy, start, stop, w, cnt, tm, tl);
                return;
            }
            auto& first = thread_scratch<OpenFocusRowScratch>().depth_first_u32;
            if (first.size() < static_cast<size_t>(w)) {
                first.resize(static_cast<size_t>(w));
            }
            for (int64_t y = start; y < stop; ++y) {
                const uint16_t* sr = src + y * src_sy;
                const uint16_t* gr = guide + y * guide_sy;
                uint16_t* orow = out + y * out_sy;
                uint64_t sum = 0;
                for (int64_t x = 0; x < cnt; ++x) {
                    sum += sr[x];
                }
                uint32_t acc = static_cast<uint32_t>((sum << 4u) / static_cast<uint64_t>(cnt));
                {
                    const uint32_t v = sr[0];
                    const uint32_t s = gr[0];
                    const uint32_t amt = ((65536u - s) * tl + s * tm) >> 16u;
                    const uint32_t st = ((4096u - 2u * amt) * acc + 2048u + (v + v) * (amt << 4u)) >> 12u;
                    acc = st;
                    first[0] = (st + 4u) >> 4u;
                }
                for (int64_t x = 1; x < w; ++x) {
                    const uint32_t v = sr[x];
                    const uint32_t p = sr[x - 1];
                    const uint32_t s = gr[x];
                    const uint32_t amt = ((65536u - s) * tl + s * tm) >> 16u;
                    const uint32_t st = ((4096u - 2u * amt) * acc + 2048u + (v + p) * (amt << 4u)) >> 12u;
                    acc = st;
                    first[x] = (st + 4u) >> 4u;
                }
                acc = first[w - 1] << 4u;
                {
                    const int64_t x = w - 1;
                    const uint32_t v = sr[x];
                    const uint32_t p = first[x];
                    const uint32_t s = gr[x];
                    const uint32_t amt = ((65536u - s) * tl + s * tm) >> 16u;
                    const uint32_t st = ((4096u - 2u * amt) * acc + 2048u + (v + p) * (amt << 4u)) >> 12u;
                    acc = st;
                    orow[x] = static_cast<uint16_t>((((st + 3u) >> 4u) + 1u + p) >> 1u);
                }
                for (int64_t x = w - 2; x >= 0; --x) {
                    const uint32_t v = sr[x];
                    const uint32_t p = sr[x + 1];
                    const uint32_t s = gr[x];
                    const uint32_t amt = ((65536u - s) * tl + s * tm) >> 16u;
                    const uint32_t st = ((4096u - 2u * amt) * acc + 2048u + (v + p) * (amt << 4u)) >> 12u;
                    acc = st;
                    orow[x] = static_cast<uint16_t>((((st + 3u) >> 4u) + 1u + first[x]) >> 1u);
                }
            }
        }
    });
}

void of_activity_rows_cpp(const uint16_t* gray, int64_t g_sy,
                          const uint16_t* fine, int64_t f_sy,
                          uint16_t* out, int64_t o_sy,
                          int64_t w, int64_t start, int64_t stop) {
    const bool use_simd = simd::use_avx2() && w >= 8;
    const auto row_bytes = w * sizeof(uint16_t);
    for (int64_t y = start; y < stop; ++y) {
        const uint16_t* gr = gray + y * g_sy;
        const uint16_t* fr = fine + y * f_sy;
        uint16_t* orow = out + y * o_sy;
        if (use_simd && (orow == gr || !byte_ranges_overlap(orow, row_bytes, gr, row_bytes))
                     && (orow == fr || !byte_ranges_overlap(orow, row_bytes, fr, row_bytes))) {
            simd::activity_row_u16_avx2(gr, fr, orow, w);
        } else {
            for (int64_t x = 0; x < w; ++x) {
                orow[x] = normalized_diff_u16(gr[x], fr[x]);
            }
        }
    }
}

void of_detail_rows_cpp(const uint16_t* gray, int64_t g_sy, int64_t gh, int64_t gw,
                        uint16_t* out, int64_t o_sy, int64_t oh, int64_t ow,
                        int64_t row_offset) {
    if (oh == 0 || ow == 0 || gh == 0 || gw == 0) {
        return;
    }
    const int64_t full_w = std::min(gw / 2, ow);
    const bool use_simd = simd::use_avx2() && full_w >= 8;
    const auto row_bytes = full_w * sizeof(uint16_t);
    for (int64_t y = 0; y < oh; ++y) {
        int64_t y0 = 2 * (y + row_offset);
        if (y0 >= gh) {
            y0 = gh - 1;
        }
        const int64_t y1 = (y0 + 1 < gh) ? (y0 + 1) : (gh - 1);
        const uint16_t* r0 = gray + y0 * g_sy;
        const uint16_t* r1 = gray + y1 * g_sy;
        uint16_t* orow = out + y * o_sy;
        if (use_simd && !byte_ranges_overlap(orow, row_bytes, r0, 2 * row_bytes)
                     && !byte_ranges_overlap(orow, row_bytes, r1, 2 * row_bytes)) {
            simd::detail_row_u16_avx2(r0, r1, orow, full_w);
        } else {
            for (int64_t x = 0; x < full_w; ++x) {
                const int64_t x0 = 2 * x;
                const int64_t a = r0[x0], b = r0[x0 + 1], c = r1[x0], d = r1[x0 + 1];
                const int64_t mean = (a + b + c + d) >> 2;
                const int64_t e = static_cast<int64_t>(normalized_diff_u16(a, mean))
                                + normalized_diff_u16(b, mean)
                                + normalized_diff_u16(c, mean)
                                + normalized_diff_u16(d, mean);
                orow[x] = static_cast<uint16_t>(e >> 2);
            }
        }
        for (int64_t x = full_w; x < ow; ++x) {
            int64_t x0 = 2 * x;
            if (x0 >= gw) {
                x0 = gw - 1;
            }
            const int64_t x1 = (x0 + 1 < gw) ? (x0 + 1) : (gw - 1);
            const int64_t a = r0[x0], b = r0[x1], c = r1[x0], d = r1[x1];
            const int64_t mean = (a + b + c + d) >> 2;
            const int64_t e = static_cast<int64_t>(normalized_diff_u16(a, mean))
                            + normalized_diff_u16(b, mean)
                            + normalized_diff_u16(c, mean)
                            + normalized_diff_u16(d, mean);
            orow[x] = static_cast<uint16_t>(e >> 2);
        }
    }
}

void of_smooth_detail_rows_cpp(const ArrayView& detail, const ArrayView& output,
                               int64_t start, int64_t stop) {
    if (start >= stop || detail.shape[0] == 0 || detail.shape[1] == 0) {
        return;
    }
    const int64_t height = detail.shape[0];
    const int64_t width = detail.shape[1];
    auto& columns = thread_scratch<OpenFocusRowScratch>().detail_columns;
    if (columns.size() < static_cast<size_t>(width)) {
        columns.resize(static_cast<size_t>(width));
    }
    const int64_t y0 = reflect_idx(start - 2, height);
    const int64_t y1 = reflect_idx(start - 1, height);
    const int64_t y2 = start;
    const int64_t y3 = reflect_idx(start + 1, height);
    const int64_t y4 = reflect_idx(start + 2, height);
    const bool packed_u16 = (detail.itemsize == 2 && output.itemsize == 2
                             && detail.stride[1] == 1 && output.stride[1] == 1);
    const uint16_t* db = packed_u16 ? static_cast<const uint16_t*>(detail.data) : nullptr;
    uint16_t* ob = packed_u16 ? static_cast<uint16_t*>(output.data) : nullptr;
    if (packed_u16) {
        const uint16_t* r0 = db + y0 * detail.stride[0];
        const uint16_t* r1 = db + y1 * detail.stride[0];
        const uint16_t* r2 = db + y2 * detail.stride[0];
        const uint16_t* r3 = db + y3 * detail.stride[0];
        const uint16_t* r4 = db + y4 * detail.stride[0];
        for (int64_t x = 0; x < width; ++x) {
            columns[x] = static_cast<int32_t>(r0[x] + r1[x] + r2[x] + r3[x] + r4[x]);
        }
    } else {
        for (int64_t x = 0; x < width; ++x) {
            columns[x] = static_cast<int32_t>(
                read_2d(detail, y0, x) + read_2d(detail, y1, x) + read_2d(detail, y2, x)
                + read_2d(detail, y3, x) + read_2d(detail, y4, x));
        }
    }
    const bool use_u64 = (detail.itemsize == 1 || detail.itemsize == 2);
    constexpr uint64_t recip25 = 0x51EB851FULL;
    for (int64_t y = start; y < stop; ++y) {
        if (packed_u16 && width >= 5) {
            uint16_t* orow = ob + y * output.stride[0];
            int32_t total = columns[2] + columns[1] + columns[0] + columns[1] + columns[2];
            orow[0] = static_cast<uint16_t>((static_cast<uint64_t>(total) * recip25) >> 35u);
            total += columns[3] - columns[2];
            orow[1] = static_cast<uint16_t>((static_cast<uint64_t>(total) * recip25) >> 35u);
            total += columns[4] - columns[1];
            for (int64_t x = 2; x < width - 3; ++x) {
                orow[x] = static_cast<uint16_t>((static_cast<uint64_t>(total) * recip25) >> 35u);
                total += columns[x + 3] - columns[x - 2];
            }
            for (int64_t x = width - 3; x < width; ++x) {
                orow[x] = static_cast<uint16_t>((static_cast<uint64_t>(total) * recip25) >> 35u);
                if (x + 1 < width) {
                    const int64_t ent = (x + 3 < width) ? (x + 3) : reflect_idx(x + 3, width);
                    const int64_t leav = (x >= 2) ? (x - 2) : reflect_idx(x - 2, width);
                    total += columns[ent] - columns[leav];
                }
            }
        } else if (width >= 5 && use_u64) {
            int32_t total = columns[2] + columns[1] + columns[0] + columns[1] + columns[2];
            write_2d(output, y, 0, static_cast<int64_t>((static_cast<uint64_t>(total) * recip25) >> 35u));
            total += columns[3] - columns[2];
            write_2d(output, y, 1, static_cast<int64_t>((static_cast<uint64_t>(total) * recip25) >> 35u));
            total += columns[4] - columns[1];
            for (int64_t x = 2; x < width - 3; ++x) {
                write_2d(output, y, x, static_cast<int64_t>((static_cast<uint64_t>(total) * recip25) >> 35u));
                total += columns[x + 3] - columns[x - 2];
            }
            for (int64_t x = width - 3; x < width; ++x) {
                write_2d(output, y, x, static_cast<int64_t>((static_cast<uint64_t>(total) * recip25) >> 35u));
                if (x + 1 < width) {
                    const int64_t ent = (x + 3 < width) ? (x + 3) : reflect_idx(x + 3, width);
                    const int64_t leav = (x >= 2) ? (x - 2) : reflect_idx(x - 2, width);
                    total += columns[ent] - columns[leav];
                }
            }
        } else {
            int64_t total = 0;
            for (int dx = -2; dx <= 2; ++dx) {
                total += columns[reflect_idx(dx, width)];
            }
            for (int64_t x = 0; x < width; ++x) {
                write_2d(output, y, x, total / 25);
                if (x + 1 < width) {
                    const int64_t ent = (x + 3 < width) ? (x + 3) : reflect_idx(x + 3, width);
                    const int64_t leav = (x >= 2) ? (x - 2) : reflect_idx(x - 2, width);
                    total += columns[ent] - columns[leav];
                }
            }
        }
        if (y + 1 < stop) {
            const int64_t ye = reflect_idx(y + 3, height);
            const int64_t yl = reflect_idx(y - 2, height);
            if (packed_u16) {
                const uint16_t* re = db + ye * detail.stride[0];
                const uint16_t* rl = db + yl * detail.stride[0];
                for (int64_t x = 0; x < width; ++x) {
                    columns[x] += static_cast<int32_t>(re[x]) - static_cast<int32_t>(rl[x]);
                }
            } else {
                for (int64_t x = 0; x < width; ++x) {
                    columns[x] += static_cast<int32_t>(read_2d(detail, ye, x) - read_2d(detail, yl, x));
                }
            }
        }
    }
}

void of_initialize_detail_rows_cpp(uint16_t* second, int64_t s_sy,
                                   uint16_t* winner, int64_t w_sy,
                                   int64_t w, int64_t start, int64_t stop) {
    for (int64_t y = start; y < stop; ++y) {
        std::memset(second + y * s_sy, 0, static_cast<size_t>(w) * sizeof(uint16_t));
        std::memset(winner + y * w_sy, 0, static_cast<size_t>(w) * sizeof(uint16_t));
    }
}

void of_select_detail_rows_cpp(const uint16_t* activity, int64_t a_sy,
                               uint16_t* best, int64_t b_sy,
                               uint16_t* second, int64_t s_sy,
                               uint16_t* winner, int64_t w_sy,
                               int64_t w, uint16_t code, int64_t start, int64_t stop) {
    const bool use_simd = simd::use_avx2() && w >= 16;
    for (int64_t y = start; y < stop; ++y) {
        const uint16_t* ar = activity + y * a_sy;
        uint16_t* br = best + y * b_sy;
        uint16_t* sr = second + y * s_sy;
        uint16_t* wr = winner + y * w_sy;
        if (use_simd) {
            simd::select_detail_row_u16_avx2(ar, br, sr, wr, w, code);
        } else {
            for (int64_t x = 0; x < w; ++x) {
                const uint16_t val = ar[x];
                if (val > br[x]) {
                    sr[x] = br[x];
                    br[x] = val;
                    wr[x] = code;
                } else if (val > sr[x]) {
                    sr[x] = val;
                }
            }
        }
    }
}

void of_detail_confidence_rows_cpp(const uint16_t* coarse, int64_t c_sy,
                                   const uint16_t* best, int64_t b_sy,
                                   uint16_t* second, int64_t s_sy,
                                   int64_t w, int64_t start, int64_t stop) {
    for (int64_t y = start; y < stop; ++y) {
        const uint16_t* cr = coarse + y * c_sy;
        const uint16_t* br = best + y * b_sy;
        uint16_t* sr = second + y * s_sy;
        for (int64_t x = 0; x < w; ++x) {
            const int64_t top = br[x];
            const int64_t gap = top - static_cast<int64_t>(sr[x]);
            sr[x] = (top >= 128 && top > 4 * (static_cast<int64_t>(cr[x]) + 1) && 2 * gap > top) ? 1 : 0;
        }
    }
}

void of_apply_detail_rows_cpp(uint16_t* depth, int64_t d_sy,
                              const uint16_t* mask, int64_t m_sy,
                              const uint16_t* winner, int64_t w_sy,
                              int64_t w, int64_t start, int64_t stop) {
    for (int64_t y = start; y < stop; ++y) {
        uint16_t* dr = depth + y * d_sy;
        const uint16_t* mr = mask + y * m_sy;
        const uint16_t* wr = winner + y * w_sy;
        for (int64_t x = 0; x < w; ++x) {
            if (mr[x]) {
                dr[x] = wr[x];
            }
        }
    }
}

void of_initialize_activity_rows_cpp(const uint16_t* activity, int64_t a_sy,
                                     uint16_t* depth, int64_t d_sy,
                                     uint16_t* votes, int64_t v_sy,
                                     int64_t w, int64_t reciprocal,
                                     int64_t start, int64_t stop) {
    for (int64_t y = start; y < stop; ++y) {
        std::memset(depth + y * d_sy, 0, static_cast<size_t>(w) * sizeof(uint16_t));
        if (votes != nullptr) {
            const uint16_t* ar = activity + y * a_sy;
            uint16_t* vr = votes + y * v_sy;
            for (int64_t x = 0; x < w; ++x) {
                vr[x] = static_cast<uint16_t>((static_cast<int64_t>(ar[x]) * reciprocal) >> 32);
            }
        }
    }
}

void of_select_activity_rows_cpp(const uint16_t* activity, int64_t a_sy,
                                 uint16_t* best, int64_t b_sy,
                                 uint16_t* depth, int64_t d_sy,
                                 uint16_t* votes, int64_t v_sy,
                                 int64_t w, uint16_t code, int64_t reciprocal,
                                 int64_t start, int64_t stop) {
    const bool use_simd = simd::use_avx2() && w >= 16
        && (votes == nullptr || (reciprocal >= 0 && reciprocal <= int64_t{0xFFFFFFFFLL}));
    const uint32_t recip_u32 = static_cast<uint32_t>(reciprocal);
    for (int64_t y = start; y < stop; ++y) {
        const uint16_t* ar = activity + y * a_sy;
        uint16_t* br = best + y * b_sy;
        uint16_t* dr = depth + y * d_sy;
        uint16_t* vr = (votes != nullptr) ? (votes + y * v_sy) : nullptr;
        if (use_simd) {
            simd::select_activity_row_u16_avx2(ar, br, dr, vr, w, code, recip_u32);
        } else if (vr != nullptr) {
            for (int64_t x = 0; x < w; ++x) {
                const uint16_t val = ar[x];
                vr[x] = static_cast<uint16_t>(vr[x] + ((static_cast<int64_t>(val) * reciprocal) >> 32));
                if (val >= br[x]) {
                    br[x] = val;
                    dr[x] = code;
                }
            }
        } else {
            for (int64_t x = 0; x < w; ++x) {
                const uint16_t val = ar[x];
                if (val >= br[x]) {
                    br[x] = val;
                    dr[x] = code;
                }
            }
        }
    }
}

void of_confidence_hist_rows_cpp(uint16_t* best, int64_t b_sy,
                                  const uint16_t* votes, int64_t v_sy,
                                  int64_t* hist, int64_t w,
                                  int64_t start, int64_t stop) {
    for (int64_t y = start; y < stop; ++y) {
        uint16_t* br = best + y * b_sy;
        const uint16_t* vr = votes + y * v_sy;
        for (int64_t x = 0; x < w; ++x) {
            int64_t conf = static_cast<int64_t>(br[x]) - static_cast<int64_t>(vr[x]);
            if (conf < 0) {
                conf = -conf;
            }
            br[x] = static_cast<uint16_t>(conf);
            hist[conf] += 1;
        }
    }
}

void of_guide_rows_cpp(uint16_t* best, int64_t b_sy, const float* lut,
                       int64_t w, int64_t start, int64_t stop) {
    constexpr float ratio = 4095.0f / 65535.0f;
    const bool use_simd = simd::use_avx2() && w >= 8;
    for (int64_t y = start; y < stop; ++y) {
        uint16_t* br = best + y * b_sy;
        if (use_simd) {
            simd::guide_row_u16_avx2(br, lut, w);
            continue;
        }
        for (int64_t x = 0; x < w; ++x) {
            const float pos = static_cast<float>(br[x]) * ratio;
            const int32_t idx = std::clamp<int32_t>(static_cast<int32_t>(pos), 0, 4094);
            const float frac = pos - static_cast<float>(idx);
            const float val = lut[idx] * (1.0f - frac) + lut[idx + 1] * frac;
            br[x] = static_cast<uint16_t>(std::clamp<int64_t>(static_cast<int64_t>(val), 0, 65535));
        }
    }
}

void of_snap_rows_cpp(uint16_t* depth, int64_t d_sy, const int32_t* lut,
                      int64_t w, int64_t step, int64_t start, int64_t stop) {
    if (start >= stop || w == 0) {
        return;
    }
    const int64_t half = step >> 1;
    if (step >= 2 && step <= 65535 && half >= 1) {
        const uint64_t step_recip = ((uint64_t{1} << 48) + static_cast<uint64_t>(step) - 1u) / static_cast<uint64_t>(step);
        const uint64_t half_recip = ((uint64_t{1} << 48) + static_cast<uint64_t>(half) - 1u) / static_cast<uint64_t>(half);
        for (int64_t y = start; y < stop; ++y) {
            uint16_t* dr = depth + y * d_sy;
            for (int64_t x = 0; x < w; ++x) {
                const int64_t block = dr[x];
                const int64_t total = half + block;
                const int64_t snapped = static_cast<int64_t>((static_cast<uint64_t>(total) * step_recip) >> 48u) * step;
                const int64_t dist = block - snapped;
                if (dist >= 0) {
                    const int64_t idx = std::min<int64_t>(1024, static_cast<int64_t>((static_cast<uint64_t>(dist << 10) * half_recip) >> 48u));
                    const int64_t corr = (half * static_cast<int64_t>(lut[idx])) >> 10;
                    dr[x] = static_cast<uint16_t>((snapped + corr) & 65535);
                } else {
                    const int64_t idx = std::min<int64_t>(1024, static_cast<int64_t>((static_cast<uint64_t>((-dist) << 10) * half_recip) >> 48u));
                    const int64_t corr = (half * static_cast<int64_t>(lut[idx])) >> 10;
                    dr[x] = static_cast<uint16_t>((snapped - corr) & 65535);
                }
            }
        }
        return;
    }
    for (int64_t y = start; y < stop; ++y) {
        uint16_t* dr = depth + y * d_sy;
        for (int64_t x = 0; x < w; ++x) {
            const int64_t block = dr[x];
            const int64_t total = half + block;
            const int64_t snapped = total - total % step;
            const int64_t dist = block - snapped;
            const int64_t sgnd = ((std::abs(dist) << 10) / half) * (dist < 0 ? -1 : 1);
            const int64_t idx = std::min<int64_t>(1024, std::abs(sgnd));
            int64_t corr = half * static_cast<int64_t>(lut[idx]) * (sgnd > 0 ? 1 : -1);
            corr = (corr >= 0) ? (corr >> 10) : -((-corr) >> 10);
            dr[x] = static_cast<uint16_t>((snapped + corr) & 65535);
        }
    }
}

namespace {

struct ResampleHorizPlan {
    int64_t first = 0;
    int64_t last = 0;
    bool is_linear2 = false;
};

ResampleHorizPlan build_resample_horiz_plan(
    int64_t ow,
    const int32_t* h_idx, int64_t hi_sy, int64_t h_taps,
    const float* h_w, int64_t hw_sy,
    const int32_t* h_cnt
) {
    ResampleHorizPlan plan{};
    if (h_taps >= 2 && (h_taps % 2) == 0) {
        auto repeats = [&](int64_t col, int64_t ref) -> bool {
            const int64_t base = h_idx[ref * hi_sy] + 2 * (col - ref);
            if (h_cnt[col] != h_taps || base < 0) {
                return false;
            }
            for (int64_t t = 0; t < h_taps; ++t) {
                if (h_w[col * hw_sy + t] != h_w[ref * hw_sy + t] || h_idx[col * hi_sy + t] != base + t) {
                    return false;
                }
            }
            return true;
        };
        while (plan.first < ow && !repeats(plan.first, plan.first)) {
            ++plan.first;
        }
        plan.last = plan.first;
        while (plan.last < ow && repeats(plan.last, plan.first)) {
            ++plan.last;
        }
    }
    if ((plan.last - plan.first) <= 1 && h_taps == 2) {
        bool all_two = true;
        for (int64_t x = 0; x < ow; ++x) {
            if (h_cnt[x] != 2) {
                all_two = false;
                break;
            }
        }
        if (all_two) {
            plan.first = 0;
            plan.last = 0;
            plan.is_linear2 = true;
        }
    }
    return plan;
}

void resample_rows_u16_with_plan(
    const uint16_t* src, int64_t s_sy, int64_t sw, int64_t src_row_base,
    uint16_t* out, int64_t o_sy, int64_t ow,
    const int32_t* v_idx, int64_t vi_sy,
    const float* v_w, int64_t vw_sy,
    const int32_t* v_cnt,
    const int32_t* h_idx, int64_t hi_sy, int64_t h_taps,
    const float* h_w, int64_t hw_sy,
    const int32_t* h_cnt,
    const ResampleHorizPlan& plan,
    int64_t start, int64_t stop
) {
    if (start >= stop || sw <= 0 || ow <= 0) {
        return;
    }
    const int64_t first = plan.first;
    const int64_t last = plan.last;

    auto& row_buf = thread_scratch<OpenFocusRowScratch>().resample_row;
    if (row_buf.size() < static_cast<size_t>(sw)) {
        row_buf.resize(static_cast<size_t>(sw));
    }
    const bool use_fma = simd::use_avx2_fma();

    for (int64_t y = start; y < stop; ++y) {
        std::fill_n(row_buf.data(), static_cast<size_t>(sw), 0.0f);
        const int32_t vc = v_cnt[y];
        const int32_t* vi_row = v_idx + y * vi_sy;
        const float* vw_row = v_w + y * vw_sy;
        for (int32_t tap = 0; tap < vc; ++tap) {
            const float wval = vw_row[tap];
            const uint16_t* sline = src + (static_cast<int64_t>(vi_row[tap]) - src_row_base) * s_sy;
            if (use_fma && sw >= 8) {
                simd::resample_u16_vert_acc_row_avx2_fma(sline, row_buf.data(), sw, wval);
            } else {
                for (int64_t x = 0; x < sw; ++x) {
                    row_buf[x] = std::fmaf(wval, static_cast<float>(sline[x]), row_buf[x]);
                }
            }
        }
        uint16_t* orow = out + y * o_sy;
        if (plan.is_linear2) {
            if (use_fma && ow >= 8) {
                simd::resample_u16_horiz_2tap_row_avx2_fma(
                    row_buf.data(), orow, ow, h_idx, hi_sy, h_w, hw_sy);
            } else {
                for (int64_t x = 0; x < ow; ++x) {
                    const int32_t* hi = h_idx + x * hi_sy;
                    const float* hw = h_w + x * hw_sy;
                    const float acc = std::fmaf(hw[1], row_buf[hi[1]],
                                                std::fmaf(hw[0], row_buf[hi[0]], 0.0f));
                    orow[x] = store_f32_code(acc);
                }
            }
            continue;
        }
        for (int64_t x = 0; x < first; ++x) {
            float acc = 0.0f;
            const int32_t hc = h_cnt[x];
            const int32_t* hi = h_idx + x * hi_sy;
            const float* hw = h_w + x * hw_sy;
            for (int32_t t = 0; t < hc; ++t) {
                acc = std::fmaf(hw[t], row_buf[hi[t]], acc);
            }
            orow[x] = store_f32_code(acc);
        }
        for (int64_t x = last; x < ow; ++x) {
            float acc = 0.0f;
            const int32_t hc = h_cnt[x];
            const int32_t* hi = h_idx + x * hi_sy;
            const float* hw = h_w + x * hw_sy;
            for (int32_t t = 0; t < hc; ++t) {
                acc = std::fmaf(hw[t], row_buf[hi[t]], acc);
            }
            orow[x] = store_f32_code(acc);
        }
        if (last > first) {
            const int64_t nrep = last - first;
            if (use_fma && nrep >= 8) {
                simd::resample_u16_horiz_rep_row_avx2_fma(
                    row_buf.data(), nullptr, orow, first, nrep,
                    h_idx + first * hi_sy, h_w + first * hw_sy, h_taps, hi_sy, hw_sy);
            } else {
                for (int64_t x = 0; x < nrep; ++x) {
                    float acc = 0.0f;
                    for (int64_t tap = 0; tap < h_taps; tap += 2) {
                        const float* line = row_buf.data() + h_idx[first * hi_sy + tap];
                        acc = std::fmaf(h_w[first * hw_sy + tap + 1], line[2 * x + 1],
                                        std::fmaf(h_w[first * hw_sy + tap], line[2 * x], acc));
                    }
                    orow[first + x] = store_f32_code(acc);
                }
            }
        }
    }
}

}

void of_resample_rows_u16_cpp(
    const uint16_t* src, int64_t s_sy, int64_t sw,
    uint16_t* out, int64_t o_sy, int64_t ow,
    const int32_t* v_idx, int64_t vi_sy, int64_t v_taps,
    const float* v_w, int64_t vw_sy,
    const int32_t* v_cnt,
    const int32_t* h_idx, int64_t hi_sy, int64_t h_taps,
    const float* h_w, int64_t hw_sy,
    const int32_t* h_cnt,
    int64_t start, int64_t stop
) {
    (void)v_taps;
    if (start >= stop || sw <= 0 || ow <= 0) {
        return;
    }
    const ResampleHorizPlan plan = build_resample_horiz_plan(ow, h_idx, hi_sy, h_taps, h_w, hw_sy, h_cnt);
    resample_rows_u16_with_plan(
        src, s_sy, sw, 0, out, o_sy, ow,
        v_idx, vi_sy, v_w, vw_sy, v_cnt,
        h_idx, hi_sy, h_taps, h_w, hw_sy, h_cnt,
        plan, start, stop);
}

void of_merge_rows_cpp(
    const ArrayView& accumulator,
    const ArrayView& image,
    const uint16_t* depth, int64_t d_sy,
    int64_t index, int64_t step,
    int64_t start, int64_t stop,
    int64_t scale, bool first, bool reverse
) {
    const int64_t width = accumulator.shape[1];
    if (first) {
        if (copy_scaled_rows(accumulator, image, start, stop, scale)) {
            return;
        }
        if (!image.is_float && !accumulator.is_float && image.ndim == 3 && accumulator.ndim == 3
                && image.shape[2] == 3 && accumulator.shape[2] == 3
                && image.stride[1] == 3 && image.stride[2] == -1
                && accumulator.stride[1] == 3 && accumulator.stride[2] == 1
                && (image.itemsize == 1 || image.itemsize == 2)
                && accumulator.itemsize == 2) {
            const uint32_t s32 = static_cast<uint32_t>(scale);
            uint16_t* ab = static_cast<uint16_t*>(accumulator.data);
            for (int64_t y = start; y < stop; ++y) {
                uint16_t* dr = ab + y * accumulator.stride[0];
                if (image.itemsize == 1) {
                    const uint8_t* sr = static_cast<const uint8_t*>(image.data) + y * image.stride[0];
                    for (int64_t x = 0; x < width; ++x) {
                        const uint8_t* sp = sr + x * 3;
                        dr[x * 3 + 0] = static_cast<uint16_t>(static_cast<uint32_t>(sp[0]) * s32);
                        dr[x * 3 + 1] = static_cast<uint16_t>(static_cast<uint32_t>(sp[-1]) * s32);
                        dr[x * 3 + 2] = static_cast<uint16_t>(static_cast<uint32_t>(sp[-2]) * s32);
                    }
                } else {
                    const uint16_t* sr = static_cast<const uint16_t*>(image.data) + y * image.stride[0];
                    for (int64_t x = 0; x < width; ++x) {
                        const uint16_t* sp = sr + x * 3;
                        dr[x * 3 + 0] = static_cast<uint16_t>(static_cast<uint32_t>(sp[0]) * s32);
                        dr[x * 3 + 1] = static_cast<uint16_t>(static_cast<uint32_t>(sp[-1]) * s32);
                        dr[x * 3 + 2] = static_cast<uint16_t>(static_cast<uint32_t>(sp[-2]) * s32);
                    }
                }
            }
            return;
        }
        if (image.ndim == 2) {
            for (int64_t y = start; y < stop; ++y) {
                for (int64_t x = 0; x < width; ++x) {
                    write_int(accumulator, y, x, read_int(image, y, x) * scale);
                }
            }
        } else {
            const int64_t channels = image.shape[2];
            for (int64_t y = start; y < stop; ++y) {
                for (int64_t x = 0; x < width; ++x) {
                    for (int64_t ch = 0; ch < channels; ++ch) {
                        write_int(accumulator, y, x, read_int(image, y, x, ch) * scale, ch);
                    }
                }
            }
        }
        return;
    }

    const int64_t base = index * step;
    if (image.ndim == 2) {
        for (int64_t y = start; y < stop; ++y) {
            const uint16_t* drow = depth + y * d_sy;
            for (int64_t x = 0; x < width; ++x) {
                int64_t w = 1024;
                int64_t delta = static_cast<int64_t>(drow[x]) - base;
                if (reverse) {
                    delta = -delta;
                }
                if (delta >= 0) {
                    if (delta > step) {
                        continue;
                    }
                } else {
                    if (delta <= -step) {
                        continue;
                    }
                    w = 1024 - ((-delta << 10) / step);
                    if (w <= 0) {
                        continue;
                    }
                }
                const int64_t val = read_int(image, y, x) * scale;
                if (w == 1024) {
                    write_int(accumulator, y, x, val);
                } else {
                    const int64_t cur = read_int(accumulator, y, x);
                    write_int(accumulator, y, x, (cur * (1024 - w) + val * w) >> 10);
                }
            }
        }
        return;
    }

    const int64_t channels = image.shape[2];
    const bool use_recip = (accumulator.ndim == 3 && (!reverse) && step >= 2 && step <= 65535
                            && channels == 3 && scale >= 1 && scale <= 256
                            && (image.itemsize == 1 || image.itemsize == 2)
                            && !image.is_float && !accumulator.is_float
                            && (accumulator.itemsize == 2 || accumulator.itemsize == 4));
    if (use_recip) {
        const int32_t s32 = static_cast<int32_t>(scale);
        const bool src_packed = (image.stride[1] == 3 && image.stride[2] == 1);
        const bool dst_packed = (accumulator.stride[1] == 3 && accumulator.stride[2] == 1);
        const bool use_avx2_skip = simd::use_avx2() && width >= 16;
        if (image.itemsize == 1 && accumulator.itemsize == 2) {
            merge_recip_packed_rows<uint8_t, uint16_t>(
                accumulator, image, depth, d_sy, base, step, start, stop, s32,
                src_packed, dst_packed, use_avx2_skip);
        } else if (image.itemsize == 1 && accumulator.itemsize == 4) {
            merge_recip_packed_rows<uint8_t, int32_t>(
                accumulator, image, depth, d_sy, base, step, start, stop, s32,
                src_packed, dst_packed, use_avx2_skip);
        } else if (image.itemsize == 2 && accumulator.itemsize == 2) {
            merge_recip_packed_rows<uint16_t, uint16_t>(
                accumulator, image, depth, d_sy, base, step, start, stop, s32,
                src_packed, dst_packed, use_avx2_skip);
        } else {
            merge_recip_packed_rows<uint16_t, int32_t>(
                accumulator, image, depth, d_sy, base, step, start, stop, s32,
                src_packed, dst_packed, use_avx2_skip);
        }
        return;
    }

    for (int64_t y = start; y < stop; ++y) {
        const uint16_t* drow = depth + y * d_sy;
        for (int64_t x = 0; x < width; ++x) {
            int64_t w = 1024;
            int64_t delta = static_cast<int64_t>(drow[x]) - base;
            if (reverse) {
                delta = -delta;
            }
            if (delta >= 0) {
                if (delta > step) {
                    continue;
                }
            } else {
                if (delta <= -step) {
                    continue;
                }
                w = 1024 - ((-delta << 10) / step);
                if (w <= 0) {
                    continue;
                }
            }
            const int64_t iw = 1024 - w;
            for (int64_t ch = 0; ch < channels; ++ch) {
                const int64_t val = read_int(image, y, x, ch) * scale;
                if (w == 1024) {
                    write_int(accumulator, y, x, val, ch);
                } else {
                    const int64_t cur = read_int(accumulator, y, x, ch);
                    write_int(accumulator, y, x, (cur * iw + val * w) >> 10, ch);
                }
            }
        }
    }
}

void of_active_source_rows_cpp(
    const uint16_t* depth, int64_t d_sy, int64_t w,
    int64_t step, uint8_t* active, int64_t active_len,
    int64_t start, int64_t stop
) {
    if (start >= stop || w == 0 || active_len <= 0) {
        return;
    }
    const int64_t last = active_len - 1;
    if (step >= 1 && step <= 65535) {
        const uint64_t recip48 = ((uint64_t{1} << 48) + static_cast<uint64_t>(step) - 1u) / static_cast<uint64_t>(step);
        const uint64_t step64 = static_cast<uint64_t>(step);
        for (int64_t y = start; y < stop; ++y) {
            const uint16_t* drow = depth + y * d_sy;
            for (int64_t x = 0; x < w; ++x) {
                const uint64_t code = drow[x];
                const int64_t raw_lower = static_cast<int64_t>((code * recip48) >> 48u);
                const int64_t lower = std::min(raw_lower, last);
                active[lower] = 1;
                if (code != static_cast<uint64_t>(raw_lower) * step64) {
                    const int64_t nxt = std::min(lower + 1, last);
                    active[nxt] = 1;
                }
            }
        }
        return;
    }
    for (int64_t y = start; y < stop; ++y) {
        const uint16_t* drow = depth + y * d_sy;
        for (int64_t x = 0; x < w; ++x) {
            const int64_t code = drow[x];
            const int64_t lower = std::clamp<int64_t>(code / step, 0, last);
            active[lower] = 1;
            if (code % step != 0) {
                active[std::min(lower + 1, last)] = 1;
            }
        }
    }
}

namespace {

inline int depth_axis_threads(int64_t pixels, int axis, int limit) {
    int64_t wanted = 1;
    if (axis != 0) {
        wanted = pixels / (128 * 1024);
    } else if (pixels >= 256 * 1024) {
        wanted = pixels / (128 * 1024);
    }
    return std::max(1, std::min(limit, static_cast<int>(wanted)));
}

}

void of_b_prepare_half_and_detail_cpp(
    const ArrayView& source,
    uint16_t* half_out, int64_t ho_sy, int64_t hh, int64_t hw,
    uint16_t* detail_out, int64_t do_sy,
    const int32_t* v_idx, int64_t vi_sy, int64_t v_taps,
    const float* v_w, int64_t vw_sy,
    const int32_t* v_cnt,
    const int32_t* h_idx, int64_t hi_sy, int64_t h_taps,
    const float* h_w, int64_t hw_sy,
    const int32_t* h_cnt,
    int64_t scale,
    int num_threads
) {
    (void)v_taps;
    const int64_t gh = source.shape[0];
    const int64_t gw = source.shape[1];
    if (gh <= 0 || gw <= 0 || hh <= 0 || hw <= 0) {
        return;
    }
    const ResampleHorizPlan h_plan = build_resample_horiz_plan(hw, h_idx, hi_sy, h_taps, h_w, hw_sy, h_cnt);
    const int threads = (gh * gw >= 65536) ? std::max(1, num_threads) : 1;

    parallel_bands(hh, 64, threads, [&](int64_t start, int64_t stop) {
        int64_t gy0 = gh - 1;
        int64_t gy1 = 0;
        const int64_t d_first = (detail_out != nullptr) ? std::max<int64_t>(0, start - 2) : start;
        const int64_t d_last = (detail_out != nullptr) ? std::min<int64_t>(hh, stop + 2) : stop;
        if (detail_out != nullptr && d_first < d_last) {
            const int64_t dy0 = std::min(gh - 1, 2 * d_first);
            const int64_t dy1 = std::min(gh - 1, 2 * (d_last - 1) + 1);
            gy0 = std::min(gy0, dy0);
            gy1 = std::max(gy1, dy1);
        }
        for (int64_t y = start; y < stop; ++y) {
            const int32_t vc = v_cnt[y];
            const int32_t* vi_row = v_idx + y * vi_sy;
            for (int32_t t = 0; t < vc; ++t) {
                const int64_t idx = vi_row[t];
                if (idx < gy0) gy0 = idx;
                if (idx > gy1) gy1 = idx;
            }
        }
        gy0 = std::clamp<int64_t>(gy0, 0, gh - 1);
        gy1 = std::clamp<int64_t>(gy1, gy0, gh - 1) + 1;
        const int64_t g_rows = gy1 - gy0;

        auto& scratch = thread_scratch<OpenFocusRowScratch>();
        auto& gray_strip = scratch.gray_strip;
        const size_t strip_elems = static_cast<size_t>(g_rows) * static_cast<size_t>(gw);
        if (gray_strip.size() < strip_elems) {
            gray_strip.resize(strip_elems);
        }

        ArrayView src_slice = source;
        src_slice.data = static_cast<uint8_t*>(source.data) + gy0 * source.stride[0] * source.itemsize;
        src_slice.shape[0] = g_rows;

        ArrayView g_view{};
        g_view.data = gray_strip.data();
        g_view.shape[0] = g_rows;
        g_view.shape[1] = gw;
        g_view.stride[0] = gw;
        g_view.stride[1] = 1;
        g_view.ndim = 2;
        g_view.itemsize = 2;
        of_gray_rows_cpp(src_slice, g_view, 0, g_rows, scale, true);

        if (detail_out != nullptr) {
            const int64_t p_rows = d_last - d_first;
            auto& pooled = scratch.pooled_detail;
            const size_t pooled_elems = static_cast<size_t>(p_rows) * static_cast<size_t>(hw);
            if (pooled.size() < pooled_elems) {
                pooled.resize(pooled_elems);
            }
            const int64_t d_src_y0 = std::min(gh - 1, 2 * d_first);
            of_detail_rows_cpp(
                gray_strip.data() + (d_src_y0 - gy0) * gw, gw,
                gh - d_src_y0, gw,
                pooled.data(), hw, p_rows, hw, 0);

            ArrayView pooled_view{};
            pooled_view.data = pooled.data();
            pooled_view.shape[0] = p_rows;
            pooled_view.shape[1] = hw;
            pooled_view.stride[0] = hw;
            pooled_view.stride[1] = 1;
            pooled_view.ndim = 2;
            pooled_view.itemsize = 2;

            ArrayView det_slice{};
            det_slice.data = detail_out + d_first * do_sy;
            det_slice.shape[0] = stop - d_first;
            det_slice.shape[1] = hw;
            det_slice.stride[0] = do_sy;
            det_slice.stride[1] = 1;
            det_slice.ndim = 2;
            det_slice.itemsize = 2;
            of_smooth_detail_rows_cpp(pooled_view, det_slice, start - d_first, stop - d_first);
        }

        resample_rows_u16_with_plan(
            gray_strip.data(), gw, gw, gy0,
            half_out, ho_sy, hw,
            v_idx, vi_sy, v_w, vw_sy, v_cnt,
            h_idx, hi_sy, h_taps, h_w, hw_sy, h_cnt,
            h_plan, start, stop);
    });
}

void of_b_activity_and_select_cpp(
    const uint16_t* half_gray, int64_t hg_sy,
    uint16_t* work_buf, int64_t wb_sy,
    const uint16_t* detail_plane, int64_t dp_sy,
    uint16_t* best, int64_t b_sy,
    uint16_t* depth, int64_t d_sy,
    uint16_t* votes, int64_t v_sy,
    uint16_t* detail_best, int64_t db_sy,
    uint16_t* detail_second, int64_t ds_sy,
    uint16_t* detail_winner, int64_t dw_sy,
    int64_t hh, int64_t hw,
    uint32_t q_fine, uint32_t t_fine, int64_t r_fine,
    uint32_t q_coarse, uint32_t t_coarse, int64_t r_coarse,
    uint16_t code, int64_t reciprocal,
    bool first, bool preserve_detail,
    int num_threads
) {
    if (hh <= 0 || hw <= 0) {
        return;
    }
    const int64_t pixels = hh * hw;
    const int threads = std::max(1, num_threads);
    const int row_threads = (pixels >= 65536) ? threads : 1;
    const int iir_x_threads = depth_axis_threads(pixels, 1, threads);
    const int iir_y_threads = depth_axis_threads(pixels, 0, threads);

    if (q_fine > 0) {
        of_depth_axis_iir_cpp(half_gray, hg_sy, nullptr, 0, work_buf, wb_sy, hh, hw,
                              q_fine, t_fine, 0, 0, r_fine, 1, iir_x_threads);
        of_depth_axis_iir_cpp(work_buf, wb_sy, nullptr, 0, work_buf, wb_sy, hh, hw,
                              q_fine, t_fine, 0, 0, r_fine, 0, iir_y_threads);
    } else if (work_buf != half_gray) {
        parallel_bands(hh, 128, row_threads, [&](int64_t s, int64_t e) {
            for (int64_t y = s; y < e; ++y) {
                std::memcpy(work_buf + y * wb_sy, half_gray + y * hg_sy, static_cast<size_t>(hw) * sizeof(uint16_t));
            }
        });
    }

    parallel_bands(hh, 128, row_threads, [&](int64_t s, int64_t e) {
        of_activity_rows_cpp(half_gray, hg_sy, work_buf, wb_sy, work_buf, wb_sy, hw, s, e);
    });

    if (q_coarse > 0) {
        of_depth_axis_iir_cpp(work_buf, wb_sy, nullptr, 0, work_buf, wb_sy, hh, hw,
                              q_coarse, t_coarse, 0, 0, r_coarse, 1, iir_x_threads);
        of_depth_axis_iir_cpp(work_buf, wb_sy, nullptr, 0, work_buf, wb_sy, hh, hw,
                              q_coarse, t_coarse, 0, 0, r_coarse, 0, iir_y_threads);
    }

    if (first) {
        parallel_bands(hh, 128, row_threads, [&](int64_t s, int64_t e) {
            if (work_buf != best) {
                for (int64_t y = s; y < e; ++y) {
                    std::memcpy(best + y * b_sy, work_buf + y * wb_sy, static_cast<size_t>(hw) * sizeof(uint16_t));
                }
            }
            if (preserve_detail) {
                if (detail_plane != detail_best) {
                    for (int64_t y = s; y < e; ++y) {
                        std::memcpy(detail_best + y * db_sy, detail_plane + y * dp_sy, static_cast<size_t>(hw) * sizeof(uint16_t));
                    }
                }
                of_initialize_detail_rows_cpp(detail_second, ds_sy, detail_winner, dw_sy, hw, s, e);
            }
            of_initialize_activity_rows_cpp(best, b_sy, depth, d_sy, votes, v_sy, hw, reciprocal, s, e);
        });
    } else {
        parallel_bands(hh, 128, row_threads, [&](int64_t s, int64_t e) {
            if (preserve_detail) {
                of_select_detail_rows_cpp(detail_plane, dp_sy, detail_best, db_sy,
                                          detail_second, ds_sy, detail_winner, dw_sy,
                                          hw, code, s, e);
            }
            of_select_activity_rows_cpp(work_buf, wb_sy, best, b_sy, depth, d_sy,
                                        votes, v_sy, hw, code, reciprocal, s, e);
        });
    }
}

void of_depth_post_confidence_and_hist_cpp(
    uint16_t* best, int64_t b_sy,
    const uint16_t* votes, int64_t v_sy,
    const uint16_t* detail_best, int64_t db_sy,
    uint16_t* detail_second, int64_t ds_sy,
    int64_t* hist_out,
    int64_t hh, int64_t hw,
    int num_threads
) {
    if (hh <= 0 || hw <= 0) {
        return;
    }
    const int threads = (hh * hw >= 65536) ? std::max(1, num_threads) : 1;
    constexpr int64_t kBand = 128;
    const int64_t n_bands = (hh + kBand - 1) / kBand;
    const bool has_votes = (votes != nullptr && hist_out != nullptr);
    const bool has_detail = (detail_best != nullptr && detail_second != nullptr);

    if (!has_votes) {
        if (has_detail) {
            parallel_bands(hh, kBand, threads, [&](int64_t s, int64_t e) {
                of_detail_confidence_rows_cpp(best, b_sy, detail_best, db_sy, detail_second, ds_sy, hw, s, e);
            });
        }
        return;
    }

    if (threads == 1 || n_bands <= 1) {
        if (has_detail) {
            of_detail_confidence_rows_cpp(best, b_sy, detail_best, db_sy, detail_second, ds_sy, hw, 0, hh);
        }
        of_confidence_hist_rows_cpp(best, b_sy, votes, v_sy, hist_out, hw, 0, hh);
        return;
    }

    std::vector<uint32_t> band_hists(static_cast<size_t>(n_bands) * 65536u, 0u);
    parallel_bands(n_bands, 1, threads, [&](int64_t b0, int64_t b1) {
        for (int64_t bi = b0; bi < b1; ++bi) {
            const int64_t s = bi * kBand;
            const int64_t e = std::min(hh, s + kBand);
            if (has_detail) {
                of_detail_confidence_rows_cpp(best, b_sy, detail_best, db_sy, detail_second, ds_sy, hw, s, e);
            }
            uint32_t* local_h = band_hists.data() + static_cast<size_t>(bi) * 65536u;
            for (int64_t y = s; y < e; ++y) {
                uint16_t* br = best + y * b_sy;
                const uint16_t* vr = votes + y * v_sy;
                for (int64_t x = 0; x < hw; ++x) {
                    int32_t conf = static_cast<int32_t>(br[x]) - static_cast<int32_t>(vr[x]);
                    if (conf < 0) conf = -conf;
                    br[x] = static_cast<uint16_t>(conf);
                    local_h[conf] += 1u;
                }
            }
        }
    });
    for (int64_t bi = 0; bi < n_bands; ++bi) {
        const uint32_t* local_h = band_hists.data() + static_cast<size_t>(bi) * 65536u;
        for (size_t k = 0; k < 65536u; ++k) {
            hist_out[k] += static_cast<int64_t>(local_h[k]);
        }
    }
}

void of_depth_guide_parallel_cpp(
    uint16_t* best, int64_t b_sy,
    const float* lut,
    int64_t hh, int64_t hw,
    int num_threads
) {
    if (hh <= 0 || hw <= 0) {
        return;
    }
    const int threads = (hh * hw >= 65536) ? std::max(1, num_threads) : 1;
    parallel_bands(hh, 128, threads, [&](int64_t s, int64_t e) {
        of_guide_rows_cpp(best, b_sy, lut, hw, s, e);
    });
}

void of_depth_snap_and_detail_parallel_cpp(
    uint16_t* depth, int64_t d_sy,
    const int32_t* snap_lut, int64_t step,
    const uint16_t* detail_second, int64_t ds_sy,
    const uint16_t* detail_winner, int64_t dw_sy,
    int64_t hh, int64_t hw,
    int num_threads
) {
    if (hh <= 0 || hw <= 0) {
        return;
    }
    const bool do_snap = (snap_lut != nullptr && (step >> 1) != 0);
    const bool has_detail = (detail_second != nullptr && detail_winner != nullptr);
    if (!do_snap && !has_detail) {
        return;
    }
    const int threads = (hh * hw >= 65536) ? std::max(1, num_threads) : 1;
    parallel_bands(hh, 128, threads, [&](int64_t s, int64_t e) {
        if (do_snap) {
            of_snap_rows_cpp(depth, d_sy, snap_lut, hw, step, s, e);
        }
        if (has_detail) {
            of_apply_detail_rows_cpp(depth, d_sy, detail_second, ds_sy, detail_winner, dw_sy, hw, s, e);
        }
    });
}

void of_resample_u16_parallel_cpp(
    const uint16_t* src, int64_t s_sy, int64_t sw,
    uint16_t* out, int64_t o_sy, int64_t oh, int64_t ow,
    const int32_t* v_idx, int64_t vi_sy, int64_t v_taps,
    const float* v_w, int64_t vw_sy,
    const int32_t* v_cnt,
    const int32_t* h_idx, int64_t hi_sy, int64_t h_taps,
    const float* h_w, int64_t hw_sy,
    const int32_t* h_cnt,
    int num_threads
) {
    (void)v_taps;
    if (oh <= 0 || ow <= 0 || sw <= 0) {
        return;
    }
    const ResampleHorizPlan plan = build_resample_horiz_plan(ow, h_idx, hi_sy, h_taps, h_w, hw_sy, h_cnt);
    const int threads = (oh * ow >= 65536) ? std::max(1, num_threads) : 1;
    parallel_bands(oh, 64, threads, [&](int64_t s, int64_t e) {
        resample_rows_u16_with_plan(
            src, s_sy, sw, 0, out, o_sy, ow,
            v_idx, vi_sy, v_w, vw_sy, v_cnt,
            h_idx, hi_sy, h_taps, h_w, hw_sy, h_cnt,
            plan, s, e);
    });
}

void of_b_active_sources_parallel_cpp(
    const uint16_t* depth, int64_t d_sy,
    int64_t h, int64_t w,
    int64_t step,
    uint8_t* active, int64_t count,
    uint8_t* tiles, int64_t tile_size,
    int num_threads
) {
    if (h <= 0 || w <= 0 || count <= 0) {
        return;
    }
    active[0] = 1;
    const int threads = (h * w >= 65536) ? std::max(1, num_threads) : 1;
    const int64_t n_bands = (h + tile_size - 1) / tile_size;
    if (tiles != nullptr) {
        const int64_t n_cols = (w + tile_size - 1) / tile_size;
        parallel_bands(n_bands, 1, threads, [&](int64_t b0, int64_t b1) {
            for (int64_t bi = b0; bi < b1; ++bi) {
                const int64_t start = bi * tile_size;
                const int64_t rows = std::min(tile_size, h - start);
                for (int64_t col = 0; col < n_cols; ++col) {
                    const int64_t left = col * tile_size;
                    const int64_t tw = std::min(tile_size, w - left);
                    uint8_t* t_ptr = tiles + (bi * n_cols + col) * count;
                    of_active_source_rows_cpp(depth + start * d_sy + left, d_sy, tw, step, t_ptr, count, 0, rows);
                }
            }
        });
        const int64_t total_tiles = n_bands * n_cols;
        for (int64_t ti = 0; ti < total_tiles; ++ti) {
            const uint8_t* t_ptr = tiles + ti * count;
            for (int64_t c = 0; c < count; ++c) {
                active[c] |= t_ptr[c];
            }
        }
    } else {
        std::vector<uint8_t> band_active(static_cast<size_t>(n_bands * count), 0u);
        parallel_bands(n_bands, 1, threads, [&](int64_t b0, int64_t b1) {
            for (int64_t bi = b0; bi < b1; ++bi) {
                const int64_t start = bi * tile_size;
                const int64_t stop = std::min(h, start + tile_size);
                of_active_source_rows_cpp(depth, d_sy, w, step,
                                          band_active.data() + bi * count, count, start, stop);
            }
        });
        for (int64_t bi = 0; bi < n_bands; ++bi) {
            const uint8_t* ba = band_active.data() + bi * count;
            for (int64_t c = 0; c < count; ++c) {
                active[c] |= ba[c];
            }
        }
    }
}

void of_b_active_row_spans_cpp(
    const uint16_t* depth, int64_t d_sy,
    int64_t h, int64_t w,
    int64_t step,
    int64_t* row_min, int64_t* row_max, int64_t count,
    int num_threads
) {
    if (row_min == nullptr || row_max == nullptr || count <= 0) {
        return;
    }
    // Empty initialization: the band reduction below keeps true minima and
    // maxima, and frames no pixel touches restore the full span afterwards
    // (frame 0 is never scanned because it initializes the accumulator).
    for (int64_t c = 0; c < count; ++c) {
        row_min[c] = h;
        row_max[c] = -1;
    }
    if (h <= 0 || w <= 0 || count < 2 || step < 1) {
        for (int64_t c = 0; c < count; ++c) {
            row_min[c] = 0;
            row_max[c] = h;
        }
        return;
    }
    // A pixel code q output-affects frame floor(q / step) always, and frame
    // floor(q / step) + 1 only for a non-zero remainder; the exact-multiple
    // boundary write of frame floor(q / step) - 1 is always overwritten by the
    // next frame's replacement write. Frame 0 initializes the accumulator and
    // already spans every row, so only frames 1..count-1 need scanning; every
    // band keeps private minima.
    const int threads = (h * w >= 65536) ? std::max(1, num_threads) : 1;
    constexpr int64_t kBandRows = 128;
    const int64_t n_bands = (h + kBandRows - 1) / kBandRows;
    std::vector<int64_t> band_min(static_cast<size_t>(n_bands) * count, h);
    std::vector<int64_t> band_max(static_cast<size_t>(n_bands) * count, -1);
    const uint64_t recip48 = ((uint64_t{1} << 48) + static_cast<uint64_t>(step) - 1u)
                             / static_cast<uint64_t>(step);
    const uint64_t step64 = static_cast<uint64_t>(step);
    parallel_bands(n_bands, 1, threads, [&](int64_t b0, int64_t b1) {
        for (int64_t bi = b0; bi < b1; ++bi) {
            const int64_t start = bi * kBandRows;
            const int64_t stop = std::min(h, start + kBandRows);
            int64_t* local_min = band_min.data() + bi * count;
            int64_t* local_max = band_max.data() + bi * count;
            for (int64_t y = start; y < stop; ++y) {
                const uint16_t* drow = depth + y * d_sy;
                for (int64_t x = 0; x < w; ++x) {
                    const uint64_t code = drow[x];
                    const int64_t raw_lower = static_cast<int64_t>((code * recip48) >> 48u);
                    // Clamp the winner index onto the last frame, but keep the
                    // unclamped value for the exact-multiple remainder test so
                    // a code of count * step still reaches frame count - 1.
                    const int64_t lower = std::min(raw_lower, count - 1);
                    if (lower >= 1) {
                        if (y < local_min[lower]) {
                            local_min[lower] = y;
                        }
                        if (y > local_max[lower]) {
                            local_max[lower] = y;
                        }
                    }
                    if (code != static_cast<uint64_t>(raw_lower) * step64) {
                        const int64_t upper = lower + 1;
                        if (upper < count) {
                            if (y < local_min[upper]) {
                                local_min[upper] = y;
                            }
                            if (y > local_max[upper]) {
                                local_max[upper] = y;
                            }
                        }
                    }
                }
            }
        }
    });
    for (int64_t bi = 0; bi < n_bands; ++bi) {
        const int64_t* local_min = band_min.data() + bi * count;
        const int64_t* local_max = band_max.data() + bi * count;
        for (int64_t c = 1; c < count; ++c) {
            if (local_max[c] >= 0) {
                if (local_min[c] < row_min[c]) {
                    row_min[c] = local_min[c];
                }
                if (local_max[c] + 1 > row_max[c]) {
                    row_max[c] = local_max[c] + 1;
                }
            }
        }
    }
    for (int64_t c = 0; c < count; ++c) {
        if (row_max[c] <= row_min[c]) {
            row_min[c] = 0;
            row_max[c] = h;
        }
    }
}

void of_b_merge_frame_parallel_cpp(
    const ArrayView& accumulator,
    const ArrayView& image,
    const uint16_t* depth, int64_t d_sy,
    int64_t index, int64_t step,
    int64_t scale, bool first,
    const uint8_t* frame_tiles, int64_t n_tile_cols, int64_t tile_size,
    int num_threads
) {
    const int64_t height = accumulator.shape[0];
    const int64_t width = accumulator.shape[1];
    if (height <= 0 || width <= 0) {
        return;
    }
    const int threads = (height * width >= 65536) ? std::max(1, num_threads) : 1;
    if (first || frame_tiles == nullptr) {
        parallel_bands(height, 64, threads, [&](int64_t start, int64_t stop) {
            of_merge_rows_cpp(accumulator, image, depth, d_sy, index, step, start, stop, scale, first, false);
        });
        return;
    }

    const int64_t n_bands = (height + tile_size - 1) / tile_size;
    parallel_bands(n_bands, 1, threads, [&](int64_t b0, int64_t b1) {
        for (int64_t bi = b0; bi < b1; ++bi) {
            const int64_t y_start = bi * tile_size;
            const int64_t rows = std::min(tile_size, height - y_start);
            const uint8_t* row_tiles = frame_tiles + bi * n_tile_cols;
            int64_t col = 0;
            while (col < n_tile_cols) {
                if (!row_tiles[col]) {
                    ++col;
                    continue;
                }
                const int64_t left = col * tile_size;
                while (col < n_tile_cols && row_tiles[col]) {
                    ++col;
                }
                const int64_t right = std::min(col * tile_size, width);
                ArrayView acc_sub = accumulator;
                acc_sub.data = static_cast<uint8_t*>(accumulator.data)
                             + (y_start * accumulator.stride[0] + left * accumulator.stride[1]) * accumulator.itemsize;
                acc_sub.shape[0] = rows;
                acc_sub.shape[1] = right - left;

                ArrayView img_sub = image;
                img_sub.data = static_cast<uint8_t*>(image.data)
                             + (y_start * image.stride[0] + left * image.stride[1]) * image.itemsize;
                img_sub.shape[0] = rows;
                img_sub.shape[1] = right - left;

                of_merge_rows_cpp(acc_sub, img_sub, depth + y_start * d_sy + left, d_sy,
                                  index, step, 0, rows, scale, false, false);
            }
        }
    });
}

}
