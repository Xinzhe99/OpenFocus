#include "openfocus_ab.hpp"
#include "openfocus_ab_internal.hpp"
#include "simd_dispatch.hpp"
#include "thread_pool.hpp"
#include "thread_scratch.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <vector>

namespace openfocus {
using namespace ab_detail;
namespace {

constexpr int64_t kAMaxResponse = 65535 * 16;
constexpr int64_t kABlendLimit = 65536;
constexpr int kASaturated = 0;
constexpr int kASharp = 1;
constexpr int kABackground = 2;

void burt_laplacian_row_impl(const ArrayView& gray, const ArrayView& reduced,
                             const ArrayView& output, int64_t y) {
    const int64_t height = reduced.shape[0];
    const int64_t width = reduced.shape[1];
    const int64_t fine_width = gray.shape[1];
    if (fine_width == 0) {
        return;
    }
    int64_t y0 = (y / 2) - ((y % 2 == 0) ? 1 : 0);
    const int64_t y1 = std::min(y0 + 1, height - 1);
    y0 = std::max<int64_t>(y0, 0);
    const int64_t wy0 = (y % 2 == 0) ? 1 : 3;
    const int64_t wy1 = 4 - wy0;

    if (gray.itemsize == 4 && reduced.itemsize == 4 && output.itemsize == 4
            && gray.stride[1] == 1 && reduced.stride[1] == 1 && output.stride[1] == 1
            && simd::use_avx2() && width >= 10) {
        const int32_t* g_row = static_cast<const int32_t*>(gray.data) + y * gray.stride[0];
        const int32_t* r0 = static_cast<const int32_t*>(reduced.data) + y0 * reduced.stride[0];
        const int32_t* r1 = static_cast<const int32_t*>(reduced.data) + y1 * reduced.stride[0];
        int32_t* o_row = static_cast<int32_t*>(output.data) + y * output.stride[0];
        const uint64_t fine_bytes = static_cast<uint64_t>(fine_width) * sizeof(int32_t);
        const uint64_t red_bytes = static_cast<uint64_t>(width) * sizeof(int32_t);
        if ((o_row == g_row || !byte_ranges_overlap(o_row, fine_bytes, g_row, fine_bytes))
                && !byte_ranges_overlap(o_row, fine_bytes, r0, red_bytes)
                && !byte_ranges_overlap(o_row, fine_bytes, r1, red_bytes)) {
            simd::burt_laplacian_row_i32_avx2(g_row, r0, r1, o_row, width, fine_width,
                                              static_cast<int32_t>(wy0), static_cast<int32_t>(wy1));
            return;
        }
    }

    int64_t left = read_2d(reduced, y0, 0) * wy0 + read_2d(reduced, y1, 0) * wy1;
    write_2d(output, y, 0, std::abs(read_2d(gray, y, 0) * 16 - left * 4));
    for (int64_t x = 1; x < width; ++x) {
        const int64_t right = read_2d(reduced, y0, x) * wy0 + read_2d(reduced, y1, x) * wy1;
        const int64_t odd = 2 * x - 1;
        write_2d(output, y, odd, std::abs(read_2d(gray, y, odd) * 16 - (3 * left + right)));
        write_2d(output, y, odd + 1, std::abs(read_2d(gray, y, odd + 1) * 16 - (left + 3 * right)));
        left = right;
    }
    if (fine_width % 2 == 0) {
        write_2d(output, y, fine_width - 1,
                 std::abs(read_2d(gray, y, fine_width - 1) * 16 - left * 4));
    }
}

inline void double_single_row_u32(
    const int32_t* laps, int64_t off, int64_t width, int level,
    uint32_t* out, uint32_t* tmp0, uint32_t* tmp1, int64_t n_out
) {
    const int steps = level - 1;
    uint32_t* src = tmp0;
    uint32_t* dst = tmp1;
    for (int64_t x = 0; x < width; ++x) {
        src[x] = static_cast<uint32_t>(laps[off + x]);
    }
    int64_t cur_len = width;
    const int64_t max_pairs = n_out / 2 + 1;
    const int64_t cap = n_out + 2;
    for (int s = 0; s < steps; ++s) {
        int64_t limit = cur_len - 1;
        if (limit > max_pairs) {
            limit = max_pairs;
        }
        for (int64_t x = 0; x < limit; ++x) {
            const uint32_t a = src[x];
            const uint32_t b = src[x + 1];
            dst[2 * x] = a + a;
            dst[2 * x + 1] = a + b;
        }
        const int64_t last_idx = 2 * limit;
        if (last_idx < cap) {
            const uint32_t a = src[limit];
            dst[last_idx] = a + a;
            cur_len = last_idx + 1;
        } else {
            cur_len = cap;
        }
        std::swap(src, dst);
    }
    const int64_t pad = int64_t{1} << (level - 2);
    const uint32_t v_first = src[0];
    const uint32_t v_last = src[cur_len - 1];
    const int64_t left_end = std::min(pad, n_out);
    for (int64_t j = 0; j < left_end; ++j) {
        out[j] = v_first;
    }
    const int64_t copy_end = std::min(pad + cur_len, n_out);
    for (int64_t j = left_end; j < copy_end; ++j) {
        out[j] = src[j - pad];
    }
    for (int64_t j = copy_end; j < n_out; ++j) {
        out[j] = v_last;
    }
}

inline void update_level_pair_u32(
    const int32_t* laps, int64_t off, int64_t width, int level,
    int64_t ya, int64_t yb, int64_t& cur_ya, int64_t& cur_yb,
    uint32_t* da, uint32_t* db, uint32_t* tmp0, uint32_t* tmp1, int64_t n_out
) {
    if (ya == cur_ya && yb == cur_yb) {
        return;
    }
    if (ya == cur_yb) {
        std::memcpy(da, db, static_cast<size_t>(n_out) * sizeof(uint32_t));
    } else if (ya != cur_ya) {
        double_single_row_u32(laps, off + ya * width, width, level, da, tmp0, tmp1, n_out);
    }
    if (yb == ya) {
        std::memcpy(db, da, static_cast<size_t>(n_out) * sizeof(uint32_t));
    } else if (yb != cur_yb) {
        double_single_row_u32(laps, off + yb * width, width, level, db, tmp0, tmp1, n_out);
    }
    cur_ya = ya;
    cur_yb = yb;
}

inline void burt_accumulate_row_i64(
    const int32_t* laps, int64_t offset, int64_t height, int64_t width,
    int32_t* response, int64_t fine_width, int level, int64_t y
) {
    if (fine_width == 0) {
        return;
    }
    const int shift = level + 1;
    const int64_t factor = int64_t{1} << level;
    const int64_t den = int64_t{1} << shift;
    const int64_t py = 2 * y + 1 - factor;
    const int64_t y0 = py >> shift;
    const int64_t fy = py - y0 * den;
    const int64_t row_a = offset + std::clamp<int64_t>(y0, 0, height - 1) * width;
    const int64_t row_b = offset + std::clamp<int64_t>(y0 + 1, 0, height - 1) * width;
    int64_t left = static_cast<int64_t>(laps[row_a]) * (den - fy)
                 + static_cast<int64_t>(laps[row_b]) * fy;
    if (level == 1) {
        response[0] += static_cast<int32_t>((left + 2) >> 2);
        for (int64_t x = 1; x < width; ++x) {
            const int64_t right = static_cast<int64_t>(laps[row_a + x]) * (den - fy)
                                + static_cast<int64_t>(laps[row_b + x]) * fy;
            const int64_t odd = 2 * x - 1;
            response[odd] += static_cast<int32_t>((3 * left + right + 8) >> 4);
            response[odd + 1] += static_cast<int32_t>((left + 3 * right + 8) >> 4);
            left = right;
        }
        if (fine_width % 2 == 0) {
            response[fine_width - 1] += static_cast<int32_t>((left + 2) >> 2);
        }
        return;
    }
    int64_t end = std::min(factor >> 1, fine_width);
    int64_t value = (left + factor) >> shift;
    for (int64_t x = 0; x < end; ++x) {
        response[x] += static_cast<int32_t>(value);
    }
    const int64_t rounding = int64_t{1} << (2 * shift - 1);
    for (int64_t col = 1; col < width; ++col) {
        const int64_t right = static_cast<int64_t>(laps[row_a + col]) * (den - fy)
                            + static_cast<int64_t>(laps[row_b + col]) * fy;
        const int64_t delta = right - left;
        const int64_t initial = left * den + delta + rounding;
        const int64_t span = std::min(factor, fine_width - end);
        for (int64_t dx = 0; dx < span; ++dx) {
            response[end + dx] += static_cast<int32_t>((initial + 2 * delta * dx) >> (2 * shift));
        }
        end += span;
        left = right;
    }
    value = (left + factor) >> shift;
    for (int64_t x = end; x < fine_width; ++x) {
        response[x] += static_cast<int32_t>(value);
    }
}

template <typename SrcT, typename DstT>
void gray_rgb3_packed_row(
    const SrcT* sr, DstT* dr, int64_t width, int64_t s1, int64_t s2,
    int64_t scale, bool depth_color
) {
    if (depth_color) {
        const uint32_t s32 = static_cast<uint32_t>(scale * 85);
        for (int64_t x = 0; x < width; ++x) {
            const SrcT* p = sr + x * s1;
            const uint32_t total = static_cast<uint32_t>(p[0])
                                 + static_cast<uint32_t>(p[s2])
                                 + static_cast<uint32_t>(p[2 * s2]);
            dr[x] = static_cast<DstT>((total * s32) >> 8u);
        }
    } else {
        for (int64_t x = 0; x < width; ++x) {
            const SrcT* p = sr + x * s1;
            const uint32_t total = static_cast<uint32_t>(p[0])
                                 + static_cast<uint32_t>(p[s2])
                                 + static_cast<uint32_t>(p[2 * s2]);
            dr[x] = static_cast<DstT>(static_cast<int64_t>(total / 3u) * scale);
        }
    }
}

template <typename SrcT, typename DstT>
int select_a_no_bg_packed_row(
    int32_t* b_row, const int32_t* response, int64_t width,
    const SrcT* irow, DstT* orow, int64_t is1, int64_t is2, int64_t os1, int64_t os2,
    int64_t scale, int state, bool use_avx2
) {
    if (use_avx2) {
        return simd::select_a_no_bg_packed_row_avx2(
            b_row, response, width, irow, sizeof(SrcT) == 1, orow, sizeof(DstT) == 2,
            is1, is2, os1, os2, scale, state, kAMaxResponse, kASharp, kASaturated);
    }
    for (int64_t x = 0; x < width; ++x) {
        const int64_t prev = b_row[x];
        if (prev == kAMaxResponse) {
            continue;
        }
        int64_t sc = response[x];
        if (sc >= kAMaxResponse) {
            sc = kAMaxResponse;
        } else if (state == kASaturated) {
            state = kASharp;
        }
        if (sc > prev) {
            b_row[x] = static_cast<int32_t>(sc);
            const SrcT* sp = irow + x * is1;
            DstT* dp = orow + x * os1;
            dp[0] = static_cast<DstT>(static_cast<int64_t>(sp[0]) * scale);
            dp[os2] = static_cast<DstT>(static_cast<int64_t>(sp[is2]) * scale);
            dp[2 * os2] = static_cast<DstT>(static_cast<int64_t>(sp[2 * is2]) * scale);
        }
    }
    return state;
}

}

void of_gray_rows_cpp(const ArrayView& image, const ArrayView& output,
                      int64_t start, int64_t stop, int64_t scale, bool depth_color) {
    if (start >= stop || image.shape[0] == 0 || image.shape[1] == 0) {
        return;
    }
    const int64_t width = image.shape[1];
    const int ndim = image.ndim;
    const int64_t channels = ndim == 2 ? 1 : image.shape[2];

    if (ndim == 2 || channels == 1) {
        for (int64_t y = start; y < stop; ++y) {
            for (int64_t x = 0; x < width; ++x) {
                write_int(output, y, x, read_int(image, y, x, 0) * scale);
            }
        }
        return;
    }
    if (channels >= 3) {
        const bool can_packed = (channels == 3 && !image.is_float && !output.is_float
                                 && output.ndim == 2 && output.stride[1] == 1
                                 && (image.itemsize == 1 || image.itemsize == 2)
                                 && (output.itemsize == 2 || output.itemsize == 4)
                                 && image.stride[1] == 3 && (image.stride[2] == 1 || image.stride[2] == -1)
                                 && (!depth_color || (scale >= 0 && scale <= 256))
                                 && (scale >= 0 && scale <= 65535));
        if (can_packed) {
            const bool rev_rgb = (image.stride[2] == -1);
            const bool avx2_ok = simd::use_avx2() && width >= 8;
            const bool out_u16 = (output.itemsize == 2);
            const uint64_t src_row_bytes = static_cast<uint64_t>(width) * 3u * static_cast<uint64_t>(image.itemsize);
            const uint64_t out_row_bytes = static_cast<uint64_t>(width) * static_cast<uint64_t>(output.itemsize);
            for (int64_t y = start; y < stop; ++y) {
                if (image.itemsize == 1) {
                    const uint8_t* sr = static_cast<const uint8_t*>(image.data) + y * image.stride[0];
                    const uint8_t* avx_sr = rev_rgb ? (sr - 2) : sr;
                    if (out_u16) {
                        uint16_t* dr = static_cast<uint16_t*>(output.data) + y * output.stride[0];
                        if (avx2_ok && !byte_ranges_overlap(dr, out_row_bytes, avx_sr, src_row_bytes)) {
                            simd::gray_rgb_u8_row_avx2(avx_sr, dr, nullptr, width, static_cast<int32_t>(scale), depth_color, true);
                        } else {
                            gray_rgb3_packed_row(sr, dr, width, image.stride[1], image.stride[2], scale, depth_color);
                        }
                    } else {
                        int32_t* dr = static_cast<int32_t*>(output.data) + y * output.stride[0];
                        if (avx2_ok && !byte_ranges_overlap(dr, out_row_bytes, avx_sr, src_row_bytes)) {
                            simd::gray_rgb_u8_row_avx2(avx_sr, nullptr, dr, width, static_cast<int32_t>(scale), depth_color, false);
                        } else {
                            gray_rgb3_packed_row(sr, dr, width, image.stride[1], image.stride[2], scale, depth_color);
                        }
                    }
                } else {
                    const uint16_t* sr = static_cast<const uint16_t*>(image.data) + y * image.stride[0];
                    const uint16_t* avx_sr = rev_rgb ? (sr - 2) : sr;
                    if (out_u16) {
                        uint16_t* dr = static_cast<uint16_t*>(output.data) + y * output.stride[0];
                        if (avx2_ok && !byte_ranges_overlap(dr, out_row_bytes, avx_sr, src_row_bytes)) {
                            simd::gray_rgb_u16_row_avx2(avx_sr, dr, nullptr, width, static_cast<int32_t>(scale), depth_color, true);
                        } else {
                            gray_rgb3_packed_row(sr, dr, width, image.stride[1], image.stride[2], scale, depth_color);
                        }
                    } else {
                        int32_t* dr = static_cast<int32_t*>(output.data) + y * output.stride[0];
                        if (avx2_ok && !byte_ranges_overlap(dr, out_row_bytes, avx_sr, src_row_bytes)) {
                            simd::gray_rgb_u16_row_avx2(avx_sr, nullptr, dr, width, static_cast<int32_t>(scale), depth_color, false);
                        } else {
                            gray_rgb3_packed_row(sr, dr, width, image.stride[1], image.stride[2], scale, depth_color);
                        }
                    }
                }
            }
            return;
        }
        if (depth_color && (image.itemsize == 1 || image.itemsize == 2) && scale >= 0 && scale <= 256) {
            const uint32_t s32 = static_cast<uint32_t>(scale * 85);
            for (int64_t y = start; y < stop; ++y) {
                for (int64_t x = 0; x < width; ++x) {
                    const uint32_t total = static_cast<uint32_t>(read_int(image, y, x, 0))
                                         + static_cast<uint32_t>(read_int(image, y, x, 1))
                                         + static_cast<uint32_t>(read_int(image, y, x, 2));
                    write_int(output, y, x, (total * s32) >> 8u);
                }
            }
        } else if (depth_color) {
            for (int64_t y = start; y < stop; ++y) {
                for (int64_t x = 0; x < width; ++x) {
                    const int64_t total = read_int(image, y, x, 0)
                                        + read_int(image, y, x, 1)
                                        + read_int(image, y, x, 2);
                    write_int(output, y, x, (total * scale * 85) >> 8);
                }
            }
        } else {
            for (int64_t y = start; y < stop; ++y) {
                for (int64_t x = 0; x < width; ++x) {
                    const uint32_t total = static_cast<uint32_t>(read_int(image, y, x, 0))
                                         + static_cast<uint32_t>(read_int(image, y, x, 1))
                                         + static_cast<uint32_t>(read_int(image, y, x, 2));
                    write_int(output, y, x, static_cast<int64_t>(total / 3u) * scale);
                }
            }
        }
        return;
    }
    for (int64_t y = start; y < stop; ++y) {
        for (int64_t x = 0; x < width; ++x) {
            const int64_t val = (read_int(image, y, x, 0) + read_int(image, y, x, 1)) / 3;
            write_int(output, y, x, val * scale);
        }
    }
}

void of_down2_rows_cpp(const ArrayView& image, const ArrayView& output,
                       int64_t start, int64_t stop, int64_t scale) {
    if (start >= stop || output.shape[0] == 0 || output.shape[1] == 0) {
        return;
    }
    const int64_t height = image.shape[0];
    const int64_t width = image.shape[1];
    const int64_t out_w = output.shape[1];
    const int64_t full_w = width / 2;

    if (image.ndim == 2) {
        if (!image.is_float && !output.is_float && output.ndim == 2
                && image.stride[1] == 1 && output.stride[1] == 1
                && (image.itemsize == 2 || image.itemsize == 4)
                && output.itemsize == 4 && scale >= 0 && scale <= 256) {
            const bool avx2_ok = simd::use_avx2() && full_w >= 8;
            int32_t* ob = static_cast<int32_t*>(output.data);
            for (int64_t y = start; y < stop; ++y) {
                const int64_t top = 2 * y;
                const int64_t bottom = (top + 1 < height) ? (top + 1) : (height - 1);
                int32_t* dst = ob + y * output.stride[0];
                if (image.itemsize == 2) {
                    const uint16_t* ib = static_cast<const uint16_t*>(image.data);
                    const uint16_t* r0 = ib + top * image.stride[0];
                    const uint16_t* r1 = ib + bottom * image.stride[0];
                    const uint64_t row_bytes = static_cast<uint64_t>(full_w) * sizeof(int32_t);
                    if (avx2_ok
                            && !byte_ranges_overlap(dst, row_bytes, r0, row_bytes)
                            && !byte_ranges_overlap(dst, row_bytes, r1, row_bytes)) {
                        simd::down2_row_u16_to_i32_avx2(r0, r1, dst, full_w, static_cast<int32_t>(scale));
                    } else {
                        for (int64_t x = 0; x < full_w; ++x) {
                            const int64_t left = 2 * x;
                            const int32_t tot = static_cast<int32_t>(r0[left]) + static_cast<int32_t>(r0[left + 1])
                                              + static_cast<int32_t>(r1[left]) + static_cast<int32_t>(r1[left + 1]);
                            dst[x] = (tot * static_cast<int32_t>(scale)) >> 2;
                        }
                    }
                    for (int64_t x = full_w; x < out_w; ++x) {
                        const int64_t left = 2 * x;
                        const int64_t right = (left + 1 < width) ? (left + 1) : (width - 1);
                        const int32_t tot = static_cast<int32_t>(r0[left]) + static_cast<int32_t>(r0[right])
                                          + static_cast<int32_t>(r1[left]) + static_cast<int32_t>(r1[right]);
                        dst[x] = (tot * static_cast<int32_t>(scale)) >> 2;
                    }
                } else {
                    const int32_t* ib = static_cast<const int32_t*>(image.data);
                    const int32_t* r0 = ib + top * image.stride[0];
                    const int32_t* r1 = ib + bottom * image.stride[0];
                    for (int64_t x = 0; x < full_w; ++x) {
                        const int64_t left = 2 * x;
                        const int64_t tot = static_cast<int64_t>(r0[left]) + r0[left + 1]
                                          + r1[left] + r1[left + 1];
                        dst[x] = static_cast<int32_t>((tot * scale) >> 2);
                    }
                    for (int64_t x = full_w; x < out_w; ++x) {
                        const int64_t left = 2 * x;
                        const int64_t right = (left + 1 < width) ? (left + 1) : (width - 1);
                        const int64_t tot = static_cast<int64_t>(r0[left]) + r0[right]
                                          + r1[left] + r1[right];
                        dst[x] = static_cast<int32_t>((tot * scale) >> 2);
                    }
                }
            }
            return;
        }
        for (int64_t y = start; y < stop; ++y) {
            const int64_t top = 2 * y;
            const int64_t bottom = (top + 1 < height) ? (top + 1) : (height - 1);
            for (int64_t x = 0; x < full_w; ++x) {
                const int64_t left = 2 * x;
                const int64_t tot = read_int(image, top, left) + read_int(image, top, left + 1)
                                  + read_int(image, bottom, left) + read_int(image, bottom, left + 1);
                write_int(output, y, x, (tot * scale) >> 2);
            }
            for (int64_t x = full_w; x < out_w; ++x) {
                const int64_t left = 2 * x;
                const int64_t right = (left + 1 < width) ? (left + 1) : (width - 1);
                const int64_t tot = read_int(image, top, left) + read_int(image, top, right)
                                  + read_int(image, bottom, left) + read_int(image, bottom, right);
                write_int(output, y, x, (tot * scale) >> 2);
            }
        }
        return;
    }
    const int64_t channels = image.shape[2];
    for (int64_t y = start; y < stop; ++y) {
        const int64_t top = 2 * y;
        const int64_t bottom = (top + 1 < height) ? (top + 1) : (height - 1);
        for (int64_t x = 0; x < full_w; ++x) {
            const int64_t left = 2 * x;
            for (int64_t ch = 0; ch < channels; ++ch) {
                const int64_t tot = read_int(image, top, left, ch) + read_int(image, top, left + 1, ch)
                                  + read_int(image, bottom, left, ch) + read_int(image, bottom, left + 1, ch);
                write_int(output, y, x, (tot * scale) >> 2, ch);
            }
        }
        for (int64_t x = full_w; x < out_w; ++x) {
            const int64_t left = 2 * x;
            const int64_t right = (left + 1 < width) ? (left + 1) : (width - 1);
            for (int64_t ch = 0; ch < channels; ++ch) {
                const int64_t tot = read_int(image, top, left, ch) + read_int(image, top, right, ch)
                                  + read_int(image, bottom, left, ch) + read_int(image, bottom, right, ch);
                write_int(output, y, x, (tot * scale) >> 2, ch);
            }
        }
    }
}

void of_burt_laplacian_rows_cpp(const ArrayView& gray, const ArrayView& reduced,
                                const ArrayView& output, int64_t start, int64_t stop) {
    for (int64_t y = start; y < stop; ++y) {
        burt_laplacian_row_impl(gray, reduced, output, y);
    }
}

int of_select_rows_a_cpp(
    const ArrayView& image,
    const ArrayView& gray,
    const ArrayView& half_gray,
    const ArrayView& laplacians,
    int levels,
    const ArrayView& best,
    const ArrayView& output,
    int64_t start,
    int64_t stop,
    int64_t scale,
    bool first,
    const ArrayView& background
) {
    const bool inline_gray = (gray.data == nullptr);
    const int64_t width = inline_gray ? image.shape[1] : gray.shape[1];
    if (start >= stop || width == 0) {
        return kASaturated;
    }

    const int64_t h0 = half_gray.shape[0];
    const int64_t w0 = half_gray.shape[1];
    const int32_t* laps = static_cast<const int32_t*>(laplacians.data);
    const int64_t n_out = (width + 1) / 2 + 1;
    const int64_t full_pairs = width / 2;
    const bool odd_width = (width & 1) == 1;

    struct SelectAScratch {
        std::vector<int32_t> response;
        std::vector<uint16_t> gray_row;
        std::vector<uint32_t> m0, m1, m2, m3, m4, m5;
        std::vector<uint32_t> da2, db2, da3, db3, da4, db4, da5, db5, tmp0, tmp1;
    };
    auto& scratch = thread_scratch<SelectAScratch>();

    auto& response = scratch.response;
    if (response.size() < static_cast<size_t>(width)) {
        response.resize(static_cast<size_t>(width));
    }
    if (inline_gray && scratch.gray_row.size() < static_cast<size_t>(width)) {
        scratch.gray_row.resize(static_cast<size_t>(width));
    }

    const bool use_fast_pyramid = (levels >= 6 && h0 >= 1 && w0 >= 1 && half_gray.itemsize == 4
                                   && (inline_gray || gray.stride[1] == 1) && half_gray.stride[1] == 1);

    int state = kASaturated;
    const int64_t channels = (image.ndim == 2) ? 1 : image.shape[2];
    const int64_t weight_col = channels;
    const int64_t stat_col = channels + 1;
    const bool has_bg = background.shape[0] > 0;

    auto& m0 = scratch.m0;
    auto& m1 = scratch.m1;
    auto& m2 = scratch.m2;
    auto& m3 = scratch.m3;
    auto& m4 = scratch.m4;
    auto& m5 = scratch.m5;
    auto& da2 = scratch.da2;
    auto& db2 = scratch.db2;
    auto& da3 = scratch.da3;
    auto& db3 = scratch.db3;
    auto& da4 = scratch.da4;
    auto& db4 = scratch.db4;
    auto& da5 = scratch.da5;
    auto& db5 = scratch.db5;
    auto& tmp0 = scratch.tmp0;
    auto& tmp1 = scratch.tmp1;
    int64_t off1 = 0, off2 = 0, off3 = 0, off4 = 0, off5 = 0, off6 = 0;
    int64_t h2 = 0, w2 = 0, h3 = 0, w3 = 0, h4 = 0, w4 = 0, h5 = 0, w5 = 0, h6 = 0, w6 = 0;
    int64_t cya2 = -1, cyb2 = -1, cya3 = -1, cyb3 = -1, cya4 = -1, cyb4 = -1, cya5 = -1, cyb5 = -1;

    if (use_fast_pyramid) {
        auto ensure = [](std::vector<uint32_t>& v, size_t n) {
            if (v.size() < n) {
                v.resize(n);
            }
        };
        ensure(m0, static_cast<size_t>(w0 + 2));
        ensure(m1, static_cast<size_t>(w0 + 2));
        ensure(m2, static_cast<size_t>(n_out));
        ensure(m3, static_cast<size_t>(n_out));
        ensure(m4, static_cast<size_t>(n_out));
        ensure(m5, static_cast<size_t>(n_out));
        ensure(da2, static_cast<size_t>(n_out));
        ensure(db2, static_cast<size_t>(n_out));
        ensure(da3, static_cast<size_t>(n_out));
        ensure(db3, static_cast<size_t>(n_out));
        ensure(da4, static_cast<size_t>(n_out));
        ensure(db4, static_cast<size_t>(n_out));
        ensure(da5, static_cast<size_t>(n_out));
        ensure(db5, static_cast<size_t>(n_out));
        ensure(tmp0, static_cast<size_t>(n_out + 4));
        ensure(tmp1, static_cast<size_t>(n_out + 4));

        off1 = 0;
        h2 = (h0 + 1) / 2; w2 = (w0 + 1) / 2;
        off2 = off1 + h0 * w0;
        h3 = (h2 + 1) / 2; w3 = (w2 + 1) / 2;
        off3 = off2 + h2 * w2;
        h4 = (h3 + 1) / 2; w4 = (w3 + 1) / 2;
        off4 = off3 + h3 * w3;
        h5 = (h4 + 1) / 2; w5 = (w4 + 1) / 2;
        off5 = off4 + h4 * w4;
        h6 = (h5 + 1) / 2; w6 = (w5 + 1) / 2;
        off6 = off5 + h5 * w5;
    }

    int32_t* best_data = static_cast<int32_t*>(best.data);
    float* bg_f32 = static_cast<float*>(background.data);
    uint32_t* bg_u32 = static_cast<uint32_t*>(background.data);

    for (int64_t y = start; y < stop; ++y) {
        ArrayView inline_gray_view{};
        if (inline_gray) {
            ArrayView img_row = image;
            img_row.data = static_cast<uint8_t*>(image.data) + y * image.stride[0] * image.itemsize;
            img_row.shape[0] = 1;
            ArrayView g_out{};
            g_out.data = scratch.gray_row.data();
            g_out.shape[0] = 1;
            g_out.shape[1] = width;
            g_out.stride[0] = width;
            g_out.stride[1] = 1;
            g_out.ndim = 2;
            g_out.itemsize = 2;
            of_gray_rows_cpp(img_row, g_out, 0, 1, scale, false);
            inline_gray_view = g_out;
            inline_gray_view.shape[0] = image.shape[0];
            inline_gray_view.stride[0] = 0;
        }
        const ArrayView& eff_gray = inline_gray ? inline_gray_view : gray;
        if (use_fast_pyramid) {
            int64_t y0 = (y / 2) - ((y & 1) == 0 ? 1 : 0);
            int64_t y1 = (y0 + 1 < h0) ? (y0 + 1) : (h0 - 1);
            if (y0 < 0) {
                y0 = 0;
            }
            const uint32_t wy0 = ((y & 1) == 0) ? 1u : 3u;
            const uint32_t wy1 = 4u - wy0;
            const int32_t* r0 = static_cast<const int32_t*>(half_gray.data) + y0 * half_gray.stride[0];
            const int32_t* r1 = static_cast<const int32_t*>(half_gray.data) + y1 * half_gray.stride[0];
            if (simd::use_avx2() && w0 >= 8) {
                simd::select_a_blend_pair_i32_avx2(r0, r1, m0.data() + 1, w0, wy0, wy1);
            } else {
                for (int64_t x = 0; x < w0; ++x) {
                    m0[x + 1] = static_cast<uint32_t>(r0[x]) * wy0 + static_cast<uint32_t>(r1[x]) * wy1;
                }
            }
            m0[0] = m0[1];
            m0[w0 + 1] = m0[w0];

            {
                const int64_t py = 2 * y - 1;
                const int64_t cy0 = py >> 2;
                const uint32_t fy1 = static_cast<uint32_t>(py - cy0 * 4);
                const uint32_t wy_1 = 4u - fy1;
                const int64_t ya = std::clamp<int64_t>(cy0, 0, h0 - 1);
                const int64_t yb = std::clamp<int64_t>(cy0 + 1, 0, h0 - 1);
                const int32_t* ra = laps + off1 + ya * w0;
                const int32_t* rb = laps + off1 + yb * w0;
                if (simd::use_avx2() && w0 >= 8) {
                    simd::select_a_blend_pair_i32_avx2(ra, rb, m1.data() + 1, w0, wy_1, fy1);
                } else {
                    for (int64_t x = 0; x < w0; ++x) {
                        m1[x + 1] = static_cast<uint32_t>(ra[x]) * wy_1 + static_cast<uint32_t>(rb[x]) * fy1;
                    }
                }
                m1[0] = m1[1];
                m1[w0 + 1] = m1[w0];
            }

            uint32_t fy2, wy2, fy3, wy3, fy4, wy4, fy5, wy5;
            {
                const int64_t py = 2 * y - 3;
                const int64_t cy0 = py >> 3;
                fy2 = static_cast<uint32_t>(py - cy0 * 8);
                wy2 = 8u - fy2;
                update_level_pair_u32(laps, off2, w2, 2,
                                      std::clamp<int64_t>(cy0, 0, h2 - 1),
                                      std::clamp<int64_t>(cy0 + 1, 0, h2 - 1),
                                      cya2, cyb2, da2.data(), db2.data(), tmp0.data(), tmp1.data(), n_out);
            }
            {
                const int64_t py = 2 * y - 7;
                const int64_t cy0 = py >> 4;
                fy3 = static_cast<uint32_t>(py - cy0 * 16);
                wy3 = 16u - fy3;
                update_level_pair_u32(laps, off3, w3, 3,
                                      std::clamp<int64_t>(cy0, 0, h3 - 1),
                                      std::clamp<int64_t>(cy0 + 1, 0, h3 - 1),
                                      cya3, cyb3, da3.data(), db3.data(), tmp0.data(), tmp1.data(), n_out);
            }
            {
                const int64_t py = 2 * y - 15;
                const int64_t cy0 = py >> 5;
                fy4 = static_cast<uint32_t>(py - cy0 * 32);
                wy4 = 32u - fy4;
                update_level_pair_u32(laps, off4, w4, 4,
                                      std::clamp<int64_t>(cy0, 0, h4 - 1),
                                      std::clamp<int64_t>(cy0 + 1, 0, h4 - 1),
                                      cya4, cyb4, da4.data(), db4.data(), tmp0.data(), tmp1.data(), n_out);
            }
            {
                const int64_t py = 2 * y - 31;
                const int64_t cy0 = py >> 6;
                fy5 = static_cast<uint32_t>(py - cy0 * 64);
                wy5 = 64u - fy5;
                update_level_pair_u32(laps, off5, w5, 5,
                                      std::clamp<int64_t>(cy0, 0, h5 - 1),
                                      std::clamp<int64_t>(cy0 + 1, 0, h5 - 1),
                                      cya5, cyb5, da5.data(), db5.data(), tmp0.data(), tmp1.data(), n_out);
            }

            if (simd::use_avx2() && n_out >= 8) {
                simd::select_a_combine_m2_to_m5_avx2(
                    da2.data(), db2.data(), m2.data(), wy2, fy2,
                    da3.data(), db3.data(), m3.data(), wy3, fy3,
                    da4.data(), db4.data(), m4.data(), wy4, fy4,
                    da5.data(), db5.data(), m5.data(), wy5, fy5,
                    n_out);
            } else {
                for (int64_t j = 0; j < n_out; ++j) {
                    m2[j] = da2[j] * wy2 + db2[j] * fy2;
                    m3[j] = da3[j] * wy3 + db3[j] * fy3;
                    m4[j] = da4[j] * wy4 + db4[j] * fy4;
                    m5[j] = da5[j] * wy5 + db5[j] * fy5;
                }
            }

            const void* g_ptr = (eff_gray.itemsize == 2)
                ? static_cast<const void*>(static_cast<const uint16_t*>(eff_gray.data) + y * eff_gray.stride[0])
                : static_cast<const void*>(static_cast<const int32_t*>(eff_gray.data) + y * eff_gray.stride[0]);
            auto read_g = [&](int64_t x) -> uint32_t {
                return (eff_gray.itemsize == 2)
                    ? static_cast<uint32_t>(static_cast<const uint16_t*>(g_ptr)[x])
                    : static_cast<uint32_t>(static_cast<const int32_t*>(g_ptr)[x]);
            };

            if (simd::use_avx2() && full_pairs >= 8) {
                simd::select_a_response_pairs_avx2(
                    g_ptr, eff_gray.itemsize == 2,
                    m0.data(), m1.data(), m2.data(), m3.data(), m4.data(), m5.data(),
                    response.data(), full_pairs);
            } else {
                for (int64_t j = 0; j < full_pairs; ++j) {
                    const int64_t ev = 2 * j;
                    const uint32_t a0_l = m0[j], a0_c = m0[j + 1], a0_r = m0[j + 2];
                    const uint32_t a1_l = m1[j], a1_c = m1[j + 1], a1_r = m1[j + 2];
                    const int32_t d0 = static_cast<int32_t>(read_g(ev) << 4u)
                                     - static_cast<int32_t>(a0_l + a0_c * 3u);
                    const int32_t d1 = static_cast<int32_t>(read_g(ev + 1) << 4u)
                                     - static_cast<int32_t>(a0_c * 3u + a0_r);
                    int32_t s0 = (d0 < 0) ? -d0 : d0;
                    int32_t s1 = (d1 < 0) ? -d1 : d1;
                    s0 += static_cast<int32_t>((a1_l + a1_c * 3u + 8u) >> 4u);
                    s1 += static_cast<int32_t>((a1_c * 3u + a1_r + 8u) >> 4u);
                    const uint32_t l2 = m2[j], r2 = m2[j + 1];
                    const uint32_t l3 = m3[j], r3 = m3[j + 1];
                    const uint32_t l4 = m4[j], r4 = m4[j + 1];
                    const uint32_t l5 = m5[j], r5 = m5[j + 1];
                    s0 += static_cast<int32_t>((l2 * 3u + r2 + 32u) >> 6u);
                    s1 += static_cast<int32_t>((l2 + r2 * 3u + 32u) >> 6u);
                    s0 += static_cast<int32_t>((l3 * 3u + r3 + 128u) >> 8u);
                    s1 += static_cast<int32_t>((l3 + r3 * 3u + 128u) >> 8u);
                    s0 += static_cast<int32_t>((l4 * 3u + r4 + 512u) >> 10u);
                    s1 += static_cast<int32_t>((l4 + r4 * 3u + 512u) >> 10u);
                    s0 += static_cast<int32_t>((l5 * 3u + r5 + 2048u) >> 12u);
                    s1 += static_cast<int32_t>((l5 + r5 * 3u + 2048u) >> 12u);
                    response[ev] = s0;
                    response[ev + 1] = s1;
                }
            }
            if (odd_width) {
                const int64_t j = full_pairs;
                const int64_t ev = 2 * j;
                const int32_t d0 = static_cast<int32_t>(read_g(ev) << 4u)
                                 - static_cast<int32_t>(m0[j] + m0[j + 1] * 3u);
                int32_t s0 = (d0 < 0) ? -d0 : d0;
                s0 += static_cast<int32_t>((m1[j] + m1[j + 1] * 3u + 8u) >> 4u);
                s0 += static_cast<int32_t>((m2[j] * 3u + m2[j + 1] + 32u) >> 6u);
                s0 += static_cast<int32_t>((m3[j] * 3u + m3[j + 1] + 128u) >> 8u);
                s0 += static_cast<int32_t>((m4[j] * 3u + m4[j + 1] + 512u) >> 10u);
                s0 += static_cast<int32_t>((m5[j] * 3u + m5[j + 1] + 2048u) >> 12u);
                response[ev] = s0;
            }
            if (levels > 6) {
                int64_t hh = h6, ww = w6, off = off6;
                for (int lv = 6; lv < levels; ++lv) {
                    burt_accumulate_row_i64(laps, off, hh, ww, response.data(), width, lv, y);
                    off += hh * ww;
                    hh = (hh + 1) / 2;
                    ww = (ww + 1) / 2;
                }
            }
        } else {
            ArrayView row_view{};
            row_view.data = response.data();
            row_view.shape[0] = 1;
            row_view.shape[1] = width;
            row_view.stride[0] = 0;
            row_view.stride[1] = 1;
            row_view.ndim = 2;
            row_view.itemsize = 4;
            burt_laplacian_row_impl(eff_gray, half_gray, row_view, y);
            int64_t hh = h0, ww = w0, off = 0;
            for (int lv = 1; lv < levels; ++lv) {
                burt_accumulate_row_i64(laps, off, hh, ww, response.data(), width, lv, y);
                off += hh * ww;
                hh = (hh + 1) / 2;
                ww = (ww + 1) / 2;
            }
        }

        int32_t* b_row = best_data + y * best.stride[0];
        const int64_t local_y = y - start;
        if (!has_bg) {
            if (!first && channels == 3 && image.ndim == 3 && output.ndim == 3
                    && !image.is_float && !output.is_float
                    && (image.itemsize == 1 || image.itemsize == 2)
                    && (output.itemsize == 2 || output.itemsize == 4)) {
                const bool avx2_skip = simd::use_avx2() && width >= 8;
                const int64_t is1 = image.stride[1], is2 = image.stride[2];
                const int64_t os1 = output.stride[1], os2 = output.stride[2];
                if (image.itemsize == 1 && output.itemsize == 2) {
                    state = select_a_no_bg_packed_row<uint8_t, uint16_t>(
                        b_row, response.data(), width,
                        static_cast<const uint8_t*>(image.data) + y * image.stride[0],
                        static_cast<uint16_t*>(output.data) + y * output.stride[0],
                        is1, is2, os1, os2, scale, state, avx2_skip);
                } else if (image.itemsize == 1 && output.itemsize == 4) {
                    state = select_a_no_bg_packed_row<uint8_t, int32_t>(
                        b_row, response.data(), width,
                        static_cast<const uint8_t*>(image.data) + y * image.stride[0],
                        static_cast<int32_t*>(output.data) + y * output.stride[0],
                        is1, is2, os1, os2, scale, state, avx2_skip);
                } else if (image.itemsize == 2 && output.itemsize == 2) {
                    state = select_a_no_bg_packed_row<uint16_t, uint16_t>(
                        b_row, response.data(), width,
                        static_cast<const uint16_t*>(image.data) + y * image.stride[0],
                        static_cast<uint16_t*>(output.data) + y * output.stride[0],
                        is1, is2, os1, os2, scale, state, avx2_skip);
                } else {
                    state = select_a_no_bg_packed_row<uint16_t, int32_t>(
                        b_row, response.data(), width,
                        static_cast<const uint16_t*>(image.data) + y * image.stride[0],
                        static_cast<int32_t*>(output.data) + y * output.stride[0],
                        is1, is2, os1, os2, scale, state, avx2_skip);
                }
                continue;
            }
            for (int64_t x = 0; x < width; ++x) {
                const int64_t prev = first ? 0 : b_row[x];
                if (prev == kAMaxResponse) {
                    continue;
                }
                int64_t sc = response[x];
                if (sc >= kAMaxResponse) {
                    sc = kAMaxResponse;
                } else if (state == kASaturated) {
                    state = kASharp;
                }
                if (first || sc > prev) {
                    b_row[x] = static_cast<int32_t>(sc);
                    if (channels == 1 && output.ndim == 2) {
                        write_int(output, y, x, read_int(image, y, x, 0) * scale);
                    } else {
                        for (int64_t ch = 0; ch < channels; ++ch) {
                            write_int(output, y, x, read_int(image, y, x, ch) * scale, ch);
                        }
                    }
                }
            }
        } else {
            float* bg_row = bg_f32 + local_y * background.stride[0];
            uint32_t* st_row = bg_u32 + local_y * background.stride[0];
            const int64_t bsx = background.stride[1];
            const int64_t bsc = background.stride[2];
            if (channels == 3 && image.ndim == 3 && output.ndim == 3
                    && !image.is_float && !output.is_float
                    && (image.itemsize == 1 || image.itemsize == 2)
                    && (output.itemsize == 2 || output.itemsize == 4)
                    && bsx == 5 && bsc == 1
                    && simd::use_avx2() && width >= 8) {
                const void* irow = (image.itemsize == 1)
                    ? static_cast<const void*>(static_cast<const uint8_t*>(image.data) + y * image.stride[0])
                    : static_cast<const void*>(static_cast<const uint16_t*>(image.data) + y * image.stride[0]);
                void* orow = (output.itemsize == 2)
                    ? static_cast<void*>(static_cast<uint16_t*>(output.data) + y * output.stride[0])
                    : static_cast<void*>(static_cast<int32_t*>(output.data) + y * output.stride[0]);
                state = simd::select_a_with_bg_packed_row_avx2(
                    b_row, response.data(), width,
                    irow, image.itemsize == 1, orow, output.itemsize == 2,
                    image.stride[1], image.stride[2], output.stride[1], output.stride[2],
                    bg_row, st_row, scale, first, state);
                continue;
            }
            for (int64_t x = 0; x < width; ++x) {
                const int64_t prev = first ? 0 : static_cast<int64_t>(b_row[x]);
                if (!first && prev == kAMaxResponse) {
                    continue;
                }
                int64_t sc = response[x];
                if (sc > kAMaxResponse) {
                    sc = kAMaxResponse;
                }
                const bool take = first || sc > prev;
                const bool collect = prev < kABlendLimit && sc < kABlendLimit;
                if (collect) {
                    state = kABackground;
                } else if (state == kASaturated && sc != kAMaxResponse) {
                    state = kASharp;
                }
                if (!(collect || take)) {
                    continue;
                }
                float factor = 1.0f;
                float weight = 0.0f;
                if (collect) {
                    const uint32_t cur_code = static_cast<uint32_t>(sc >> 4);
                    const int64_t px_off = x * bsx;
                    if (first) {
                        st_row[px_off + stat_col * bsc] = cur_code;
                        weight = (sc != 0) ? 1.0f : 0.0f;
                        bg_row[px_off + weight_col * bsc] = weight;
                    } else {
                        const uint32_t packed = st_row[px_off + stat_col * bsc];
                        uint32_t minimum = packed & 4095u;
                        uint32_t second = packed >> 12u;
                        if (sc == 0) {
                            if (minimum) {
                                st_row[px_off + stat_col * bsc] = second << 12u;
                            }
                            continue;
                        }
                        if (take) {
                            second = static_cast<uint32_t>(prev >> 4);
                            const float ratio = static_cast<float>(prev) / static_cast<float>(sc);
                            factor = ratio * ratio;
                            factor *= factor;
                            weight = 1.0f;
                            bg_row[px_off + weight_col * bsc] = bg_row[px_off + weight_col * bsc] * factor + weight;
                        } else {
                            if (cur_code > second) {
                                second = cur_code;
                            }
                            const float ratio = static_cast<float>(sc) / static_cast<float>(prev);
                            weight = ratio * ratio;
                            weight *= weight;
                            bg_row[px_off + weight_col * bsc] += weight;
                        }
                        if (cur_code < minimum) {
                            minimum = cur_code;
                        }
                        st_row[px_off + stat_col * bsc] = (second << 12u) | minimum;
                    }
                }
                const int64_t px_off = x * bsx;
                for (int64_t ch = 0; ch < channels; ++ch) {
                    const int64_t val = read_int(image, y, x, ch) * scale;
                    if (collect) {
                        float weighted = static_cast<float>(val) * weight;
                        if (!first) {
                            weighted = bg_row[px_off + ch * bsc] * factor + weighted;
                        }
                        bg_row[px_off + ch * bsc] = weighted;
                    }
                    if (take) {
                        if (output.ndim == 2) {
                            write_int(output, y, x, val);
                        } else {
                            write_int(output, y, x, val, ch);
                        }
                    }
                }
                if (take) {
                    b_row[x] = static_cast<int32_t>(sc);
                }
            }
        }
    }
    return state;
}

void of_blend_low_response_rows_cpp(
    const ArrayView& output,
    const ArrayView& best,
    const ArrayView& background,
    int64_t start,
    int64_t stop
) {
    const int64_t width = best.shape[1];
    const int64_t channels = (output.ndim == 2) ? 1 : output.shape[2];
    const int64_t stat_col = channels + 1;
    const int32_t* best_data = static_cast<const int32_t*>(best.data);
    const float* bg_f32 = static_cast<const float*>(background.data);
    const uint32_t* bg_u32 = static_cast<const uint32_t*>(background.data);

    const bool packed_u16_rgb = (output.ndim == 3 && channels == 3 && output.itemsize == 2
                                 && output.stride[1] == 3 && output.stride[2] == 1
                                 && background.stride[1] == 5 && background.stride[2] == 1);

    for (int64_t y = start; y < stop; ++y) {
        const int64_t local_y = y - start;
        const int32_t* b_row = best_data + y * best.stride[0];
        const float* bg_row = bg_f32 + local_y * background.stride[0];
        const uint32_t* st_row = bg_u32 + local_y * background.stride[0];
        const int64_t bsx = background.stride[1];
        const int64_t bsc = background.stride[2];
        uint16_t* o_u16_row = packed_u16_rgb
            ? (static_cast<uint16_t*>(output.data) + y * output.stride[0])
            : nullptr;

        for (int64_t x = 0; x < width; ++x) {
            const int64_t score = b_row[x];
            if (score >= kABlendLimit) {
                continue;
            }
            const int64_t px_off = x * bsx;
            const int64_t packed = st_row[px_off + stat_col * bsc];
            if ((score >> 4) == (packed & 4095)) {
                continue;
            }
            const int64_t second = (packed >> 12) << 4;
            const int64_t gap = std::max<int64_t>(0, score - second);
            if (gap * 2 >= score) {
                continue;
            }
            const int64_t confidence = std::min(score, 5 * score - 10 * gap);
            const float strength = (static_cast<float>(std::min<int64_t>(32768, kABlendLimit - score)) / 32768.0f)
                                 * static_cast<float>(confidence) / static_cast<float>(score);
            const float denom = bg_row[px_off + channels * bsc];
            if (!(denom > 0.0f)) {
                continue;
            }
            const float inv_s = 1.0f - strength;
            if (packed_u16_rgb) {
                uint16_t* op = o_u16_row + x * 3;
                for (int ch = 0; ch < 3; ++ch) {
                    const float avg = bg_row[px_off + ch] / denom;
                    const float val = static_cast<float>(op[ch]) * inv_s + avg * strength;
                    op[ch] = static_cast<uint16_t>(std::clamp<int64_t>(static_cast<int64_t>(val + 0.5f), 0, 65535));
                }
            } else {
                for (int64_t ch = 0; ch < channels; ++ch) {
                    const float avg = bg_row[px_off + ch * bsc] / denom;
                    const int64_t cur = (output.ndim == 2) ? read_int(output, y, x) : read_int(output, y, x, ch);
                    const float val = static_cast<float>(cur) * inv_s + avg * strength;
                    const int64_t iv = std::clamp<int64_t>(static_cast<int64_t>(val + 0.5f), 0, 65535);
                    if (output.ndim == 2) {
                        write_int(output, y, x, iv);
                    } else {
                        write_int(output, y, x, iv, ch);
                    }
                }
            }
        }
    }
}

void of_output_u16_to_u8_rows_cpp(
    const ArrayView& code, const ArrayView& output,
    int64_t start, int64_t stop, bool e37
) {
    const int64_t width = code.shape[1];
    const int64_t channels = (code.ndim == 2) ? 1 : code.shape[2];
    const uint16_t* cd = static_cast<const uint16_t*>(code.data);
    uint8_t* od = static_cast<uint8_t*>(output.data);
    const bool packed = (code.ndim == 2 && code.stride[1] == 1 && output.stride[1] == 1)
                     || (code.ndim == 3 && output.ndim == 3 && code.stride[2] == 1
                         && output.stride[2] == 1 && code.stride[1] == channels
                         && output.stride[1] == channels);
    const int64_t elems = width * channels;
    const bool use_simd = packed && simd::use_avx2() && elems >= 16 && (!e37 || channels <= 3);

    for (int64_t y = start; y < stop; ++y) {
        if (use_simd) {
            simd::output_u16_to_u8_row_avx2(
                cd + y * code.stride[0], od + y * output.stride[0], elems, e37);
        } else if (code.ndim == 2) {
            const uint16_t* cr = cd + y * code.stride[0];
            uint8_t* orow = od + y * output.stride[0];
            for (int64_t x = 0; x < width; ++x) {
                uint16_t v = cr[x * code.stride[1]] >> 8u;
                orow[x * output.stride[1]] = static_cast<uint8_t>((e37 && v > 0) ? (v - 1) : v);
            }
        } else {
            for (int64_t x = 0; x < width; ++x) {
                for (int64_t ch = 0; ch < channels; ++ch) {
                    const uint16_t cval = cd[y * code.stride[0] + x * code.stride[1] + ch * code.stride[2]];
                    uint16_t v = cval >> 8u;
                    if (e37 && ch < 3 && v > 0) {
                        v -= 1;
                    }
                    od[y * output.stride[0] + x * output.stride[1] + ch * output.stride[2]] = static_cast<uint8_t>(v);
                }
            }
        }
    }
}

void of_output_u16_to_f32_rows_cpp(
    const ArrayView& code, const ArrayView& output,
    int64_t start, int64_t stop, float factor
) {
    const int64_t width = code.shape[1];
    const int64_t channels = (code.ndim == 2) ? 1 : code.shape[2];
    const uint16_t* cd = static_cast<const uint16_t*>(code.data);
    float* od = static_cast<float*>(output.data);
    const bool packed = (code.ndim == 2 && code.stride[1] == 1 && output.stride[1] == 1)
                     || (code.ndim == 3 && output.ndim == 3 && code.stride[2] == 1
                         && output.stride[2] == 1 && code.stride[1] == channels
                         && output.stride[1] == channels);
    const int64_t elems = width * channels;
    const bool use_simd = packed && simd::use_avx2() && elems >= 8;

    for (int64_t y = start; y < stop; ++y) {
        if (use_simd) {
            simd::output_u16_to_f32_row_avx2(
                cd + y * code.stride[0], od + y * output.stride[0], elems, factor);
        } else if (code.ndim == 2) {
            const uint16_t* cr = cd + y * code.stride[0];
            float* orow = od + y * output.stride[0];
            for (int64_t x = 0; x < width; ++x) {
                orow[x * output.stride[1]] = static_cast<float>(cr[x * code.stride[1]]) * factor;
            }
        } else {
            for (int64_t x = 0; x < width; ++x) {
                for (int64_t ch = 0; ch < channels; ++ch) {
                    const uint16_t cval = cd[y * code.stride[0] + x * code.stride[1] + ch * code.stride[2]];
                    od[y * output.stride[0] + x * output.stride[1] + ch * output.stride[2]] = static_cast<float>(cval) * factor;
                }
            }
        }
    }
}

void of_a_process_frame_cpp(
    const ArrayView& image,
    const ArrayView& half_gray,
    const ArrayView& laplacians,
    int32_t* coarse_scratch,
    int levels,
    int last_weight,
    const ArrayView& best,
    const ArrayView& output,
    const ArrayView& background,
    int32_t* band_state,
    int64_t n_slots,
    int64_t band,
    int64_t scale,
    bool first,
    int num_threads
) {
    const int64_t height = image.shape[0];
    const int64_t width = image.shape[1];
    if (height <= 0 || width <= 0) {
        return;
    }
    const int64_t h0 = half_gray.shape[0];
    const int64_t w0 = half_gray.shape[1];
    const int threads = (height * width >= 262144) ? std::max(1, num_threads) : 1;

    {
        const int h0_threads = (h0 * w0 >= 65536) ? threads : 1;
        parallel_bands(h0, 64, h0_threads, [&](int64_t start, int64_t stop) {
            const int64_t gy0 = 2 * start;
            const int64_t gy1 = std::min(height, 2 * stop);
            const int64_t g_rows = gy1 - gy0;
            auto& g_strip = thread_scratch<OpenFocusRowScratch>().gray_strip;
            const size_t need = static_cast<size_t>(g_rows) * static_cast<size_t>(width);
            if (g_strip.size() < need) {
                g_strip.resize(need);
            }
            ArrayView img_sub = image;
            img_sub.data = static_cast<uint8_t*>(image.data) + gy0 * image.stride[0] * image.itemsize;
            img_sub.shape[0] = g_rows;

            ArrayView g_view{};
            g_view.data = g_strip.data();
            g_view.shape[0] = g_rows;
            g_view.shape[1] = width;
            g_view.stride[0] = width;
            g_view.stride[1] = 1;
            g_view.ndim = 2;
            g_view.itemsize = 2;
            of_gray_rows_cpp(img_sub, g_view, 0, g_rows, scale, false);

            ArrayView hg_sub = half_gray;
            hg_sub.data = static_cast<int32_t*>(half_gray.data) + start * half_gray.stride[0];
            hg_sub.shape[0] = stop - start;
            of_down2_rows_cpp(g_view, hg_sub, 0, stop - start, 1);
        });
    }

    if (levels > 1) {
        const int64_t h1 = (h0 + 1) / 2;
        const int64_t w1 = (w0 + 1) / 2;
        const int64_t slot_elems = h1 * w1;
        int32_t* lap_base = static_cast<int32_t*>(laplacians.data);
        int64_t lap_offset = 0;

        ArrayView cur_view = half_gray;
        for (int lv = 1; lv < levels; ++lv) {
            const int64_t ch = cur_view.shape[0];
            const int64_t cw = cur_view.shape[1];
            const int64_t nh = (ch + 1) / 2;
            const int64_t nw = (cw + 1) / 2;
            int32_t* red_ptr = coarse_scratch + ((lv & 1) ? 0 : slot_elems);
            ArrayView red_view{};
            red_view.data = red_ptr;
            red_view.shape[0] = nh;
            red_view.shape[1] = nw;
            red_view.stride[0] = nw;
            red_view.stride[1] = 1;
            red_view.ndim = 2;
            red_view.itemsize = 4;
            red_view.is_signed = true;

            const int red_threads = (nh * nw >= 262144) ? threads : 1;
            parallel_bands(nh, 128, red_threads, [&](int64_t s, int64_t e) {
                of_down2_rows_cpp(cur_view, red_view, s, e, 1);
            });

            ArrayView lap_view{};
            lap_view.data = lap_base + lap_offset;
            lap_view.shape[0] = ch;
            lap_view.shape[1] = cw;
            lap_view.stride[0] = cw;
            lap_view.stride[1] = 1;
            lap_view.ndim = 2;
            lap_view.itemsize = 4;
            lap_view.is_signed = true;

            const int lap_threads = (ch * cw >= 262144) ? threads : 1;
            parallel_bands(ch, 128, lap_threads, [&](int64_t s, int64_t e) {
                of_burt_laplacian_rows_cpp(cur_view, red_view, lap_view, s, e);
                if (lv == levels - 1 && last_weight != 2048) {
                    auto* lap = static_cast<int32_t*>(lap_view.data);
                    for (int64_t i = s * cw; i < e * cw; ++i) {
                        lap[i] = (lap[i] * last_weight + 1024) >> 11;
                    }
                }
            });

            lap_offset += ch * cw;
            cur_view = red_view;
        }
    }

    ArrayView null_gray{};
    null_gray.data = nullptr;
    null_gray.shape[0] = height;
    null_gray.shape[1] = width;
    null_gray.stride[1] = 1;
    null_gray.ndim = 2;
    null_gray.itemsize = 2;

    parallel_bands(n_slots, 1, threads, [&](int64_t s0, int64_t s1) {
        for (int64_t slot = s0; slot < s1; ++slot) {
            const int32_t st = band_state[slot];
            if (st == kASaturated) {
                continue;
            }
            const int64_t y_start = slot * band;
            const int64_t y_stop = std::min(height, y_start + band);
            ArrayView bg_slice = background;
            if (st == kABackground && background.shape[0] > 0) {
                bg_slice.data = static_cast<float*>(background.data) + y_start * background.stride[0];
                bg_slice.shape[0] = y_stop - y_start;
            } else {
                bg_slice.shape[0] = 0;
            }
            band_state[slot] = of_select_rows_a_cpp(
                image, null_gray, half_gray, laplacians, levels,
                best, output, y_start, y_stop, scale, first, bg_slice);
        }
    });
}

void of_a_blend_background_parallel_cpp(
    const ArrayView& output,
    const ArrayView& best,
    const ArrayView& background,
    const int32_t* band_state,
    int64_t n_slots,
    int64_t band,
    int num_threads
) {
    const int64_t height = output.shape[0];
    const int64_t width = output.shape[1];
    if (height <= 0 || width <= 0 || n_slots <= 0) {
        return;
    }
    const int threads = (height * width >= 262144) ? std::max(1, num_threads) : 1;
    parallel_bands(n_slots, 1, threads, [&](int64_t s0, int64_t s1) {
        for (int64_t slot = s0; slot < s1; ++slot) {
            if (band_state[slot] != kABackground) {
                continue;
            }
            const int64_t y_start = slot * band;
            const int64_t y_stop = std::min(height, y_start + band);
            ArrayView bg_slice = background;
            bg_slice.data = static_cast<float*>(background.data) + y_start * background.stride[0];
            bg_slice.shape[0] = y_stop - y_start;
            of_blend_low_response_rows_cpp(output, best, bg_slice, y_start, y_stop);
        }
    });
}

void of_output_codes_parallel_cpp(
    const ArrayView& code,
    const ArrayView& output,
    bool is_u8,
    bool e37,
    float factor,
    int num_threads
) {
    const int64_t height = code.shape[0];
    const int64_t width = code.shape[1];
    if (height <= 0 || width <= 0) {
        return;
    }
    const int threads = (height * width >= 65536) ? std::max(1, num_threads) : 1;
    parallel_bands(height, 64, threads, [&](int64_t start, int64_t stop) {
        if (is_u8) {
            of_output_u16_to_u8_rows_cpp(code, output, start, stop, e37);
        } else {
            of_output_u16_to_f32_rows_cpp(code, output, start, stop, factor);
        }
    });
}

}
