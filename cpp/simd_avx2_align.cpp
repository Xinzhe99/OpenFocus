#include "alignment_kernels.hpp"
#include "simd_avx2_common.hpp"
#include "simd_dispatch.hpp"
#include "thread_pool.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <vector>

namespace openfocus {
namespace simd {

#if OPENFOCUS_X86_64

namespace {

constexpr uint32_t kAlignDownW0 = 12u;
constexpr uint32_t kAlignDownW1 = 64u;
constexpr uint32_t kAlignDownW2 = 37u;
constexpr uint32_t kAlignDownW3 = 2u;
constexpr uint32_t kDiv3Magic = 0xAAAAAAABu;
constexpr uint32_t kDiv115Magic = 0x0239E0D6u;
constexpr float kAlignClampEdge = 1.0010000467300415f;

inline __m256i div3_epu32_avx2(__m256i sum) {
    const __m256i vm = _mm256_set1_epi32(static_cast<int32_t>(kDiv3Magic));
    const __m256i q_even = _mm256_srli_epi64(_mm256_mul_epu32(sum, vm), 33);
    const __m256i q_odd = _mm256_srli_epi32(
        _mm256_mul_epu32(_mm256_srli_epi64(sum, 32), vm), 1);
    return _mm256_blend_epi32(q_even, q_odd, 0xAA);
}

inline __m256i div115_round_epu32_avx2(__m256i v) {
    const __m256i v57 = _mm256_add_epi32(v, _mm256_set1_epi32(57));
    const __m256i vm = _mm256_set1_epi32(static_cast<int32_t>(kDiv115Magic));
    const __m256i q_even = _mm256_srli_epi64(_mm256_mul_epu32(v57, vm), 32);
    const __m256i q_odd = _mm256_mul_epu32(_mm256_srli_epi64(v57, 32), vm);
    return _mm256_blend_epi32(q_even, q_odd, 0xAA);
}

template <bool BgrRev>
inline __m128i bilinear_rgb_pair(const uint16_t* p0, const uint16_t* p1, uint32_t fx, uint32_t fy) {
    const __m128i shuf = BgrRev
        ? _mm_setr_epi8(4, 5, 10, 11, 2, 3, 8, 9, 0, 1, 6, 7, -1, -1, -1, -1)
        : _mm_setr_epi8(0, 1, 6, 7, 2, 3, 8, 9, 4, 5, 10, 11, -1, -1, -1, -1);
    const __m128i bias = _mm_set1_epi16(static_cast<int16_t>(0x8000));
    const __m128i unbias = _mm_set1_epi32(1 << 23);
    const __m128i weights = _mm_set1_epi32(static_cast<int32_t>((256u - fx) | (fx << 16u)));
    const __m128i row0 = _mm_shuffle_epi8(_mm_loadu_si128(reinterpret_cast<const __m128i*>(p0)), shuf);
    const __m128i row1 = _mm_shuffle_epi8(_mm_loadu_si128(reinterpret_cast<const __m128i*>(p1)), shuf);
    const __m128i top = _mm_add_epi32(_mm_madd_epi16(_mm_xor_si128(row0, bias), weights), unbias);
    const __m128i bot = _mm_add_epi32(_mm_madd_epi16(_mm_xor_si128(row1, bias), weights), unbias);
    return _mm_srli_epi32(
        _mm_add_epi32(_mm_slli_epi32(top, 8),
                      _mm_mullo_epi32(_mm_sub_epi32(bot, top), _mm_set1_epi32(static_cast<int32_t>(fy)))), 16);
}

template <bool BgrRev>
inline __m128i bilinear_rgb_pair(const uint8_t* p0, const uint8_t* p1, uint32_t fx, uint32_t fy) {
    const __m128i shuf = BgrRev
        ? _mm_setr_epi8(2, -1, 5, -1, 1, -1, 4, -1, 0, -1, 3, -1, -1, -1, -1, -1)
        : _mm_setr_epi8(0, -1, 3, -1, 1, -1, 4, -1, 2, -1, 5, -1, -1, -1, -1, -1);
    const __m128i weights = _mm_set1_epi32(static_cast<int32_t>((256u - fx) | (fx << 16u)));
    const __m128i row0 = _mm_shuffle_epi8(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(p0)), shuf);
    const __m128i row1 = _mm_shuffle_epi8(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(p1)), shuf);
    const __m128i top = _mm_madd_epi16(row0, weights);
    const __m128i bot = _mm_madd_epi16(row1, weights);
    return _mm_srli_epi32(
        _mm_add_epi32(_mm_slli_epi32(top, 8),
                      _mm_mullo_epi32(_mm_sub_epi32(bot, top), _mm_set1_epi32(static_cast<int32_t>(fy)))), 16);
}

inline void store_rgb_lanes(__m128i value, uint16_t* dp, bool spill) {
    const __m128i packed = _mm_packus_epi32(value, value);
    if (spill) {
        _mm_storel_epi64(reinterpret_cast<__m128i*>(dp), packed);
    } else {
        const uint32_t two = static_cast<uint32_t>(_mm_cvtsi128_si32(packed));
        dp[0] = static_cast<uint16_t>(two);
        dp[1] = static_cast<uint16_t>(two >> 16u);
        dp[2] = static_cast<uint16_t>(_mm_extract_epi16(packed, 2));
    }
}

inline void store_rgb_lanes(__m128i value, uint8_t* dp, bool spill) {
    const __m128i words = _mm_packus_epi32(value, value);
    const uint32_t bytes = static_cast<uint32_t>(_mm_cvtsi128_si32(_mm_packus_epi16(words, words)));
    if (spill) {
        std::memcpy(dp, &bytes, sizeof(bytes));
    } else {
        dp[0] = static_cast<uint8_t>(bytes);
        dp[1] = static_cast<uint8_t>(bytes >> 8u);
        dp[2] = static_cast<uint8_t>(bytes >> 16u);
    }
}

template <typename T, int Channels, bool BgrRev>
inline void warp_pixel(
    const T* r0, const T* r1, T* dp, int32_t ix, int32_t jx, uint32_t fxx, uint32_t fyy,
    int32_t len_x, bool spill
) {
    const int64_t ixx = static_cast<int64_t>(ix) * Channels;
    const int64_t jxx = static_cast<int64_t>(jx) * Channels;
    if constexpr (Channels == 1) {
        (void)len_x;
        (void)spill;
        const uint32_t gxx = 256u - fxx;
        const uint32_t gyy = 256u - fyy;
        const uint32_t top = static_cast<uint32_t>(r0[ixx]) * gxx + static_cast<uint32_t>(r0[jxx]) * fxx;
        const uint32_t bot = static_cast<uint32_t>(r1[ixx]) * gxx + static_cast<uint32_t>(r1[jxx]) * fxx;
        dp[0] = static_cast<T>((top * gyy + bot * fyy) >> 16u);
    } else {
        if (jx == ix + 1 && ix <= len_x - 3) {
            store_rgb_lanes(bilinear_rgb_pair<BgrRev>(r0 + ixx, r1 + ixx, fxx, fyy), dp, spill);
            return;
        }
        const uint32_t gxx = 256u - fxx;
        const uint32_t gyy = 256u - fyy;
        for (int c = 0; c < 3; ++c) {
            const int sc = BgrRev ? (2 - c) : c;
            const uint32_t top = static_cast<uint32_t>(r0[ixx + sc]) * gxx
                               + static_cast<uint32_t>(r0[jxx + sc]) * fxx;
            const uint32_t bot = static_cast<uint32_t>(r1[ixx + sc]) * gxx
                               + static_cast<uint32_t>(r1[jxx + sc]) * fxx;
            dp[c] = static_cast<T>((top * gyy + bot * fyy) >> 16u);
        }
    }
}

template <typename T, int Channels, bool BgrRev>
inline void warp_chunk_8(
    const T* img, int64_t img_s0, int64_t src_y0,
    T* out_row, int64_t ox,
    const int32_t* ix, const int32_t* jx, const int32_t* iy, const int32_t* jy,
    const uint32_t* fx, const uint32_t* fy, int inv_mask, int32_t len_x, bool more_after
) {
    for (int k = 0; k < 8; ++k) {
        T* dp = out_row + (ox + k) * Channels;
        if ((inv_mask >> k) & 1) {
            for (int c = 0; c < Channels; ++c) {
                dp[c] = 0;
            }
            continue;
        }
        const T* r0 = img + (static_cast<int64_t>(iy[k]) - src_y0) * img_s0;
        const T* r1 = img + (static_cast<int64_t>(jy[k]) - src_y0) * img_s0;
        warp_pixel<T, Channels, BgrRev>(r0, r1, dp, ix[k], jx[k], fx[k], fy[k], len_x, k < 7 || more_after);
    }
}

inline __m256i dense_weights(__m256i frac) {
    return _mm256_or_si256(_mm256_sub_epi32(_mm256_set1_epi32(256), frac), _mm256_slli_epi32(frac, 16));
}

inline __m256i dense_vertical(__m256i top, __m256i bot, __m256i fy) {
    return _mm256_srli_epi32(
        _mm256_add_epi32(_mm256_slli_epi32(top, 8), _mm256_mullo_epi32(_mm256_sub_epi32(bot, top), fy)), 16);
}

inline int32_t lane0_epi32(__m256i v) {
    return _mm_cvtsi128_si32(_mm256_castsi256_si128(v));
}

inline bool dense_chunk(__m256i ix, __m256i jx, __m256i iy, __m256i jy) {
    const __m256i first = _mm256_setzero_si256();
    const __m256i steps = _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7);
    const __m256i columns = _mm256_and_si256(
        _mm256_cmpeq_epi32(ix, _mm256_add_epi32(_mm256_permutevar8x32_epi32(ix, first), steps)),
        _mm256_cmpeq_epi32(jx, _mm256_add_epi32(ix, _mm256_set1_epi32(1))));
    const __m256i rows = _mm256_and_si256(
        _mm256_cmpeq_epi32(iy, _mm256_permutevar8x32_epi32(iy, first)),
        _mm256_cmpeq_epi32(jy, _mm256_permutevar8x32_epi32(jy, first)));
    return _mm256_movemask_epi8(_mm256_and_si256(columns, rows)) == -1;
}

inline bool dense_columns(const int32_t* ix, const int32_t* jx, const uint8_t* inv_x) {
    uint64_t invalid = 0;
    std::memcpy(&invalid, inv_x, sizeof(invalid));
    if (invalid != 0) {
        return false;
    }
    const __m256i vix = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ix));
    const __m256i vjx = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(jx));
    const __m256i same = _mm256_and_si256(
        _mm256_cmpeq_epi32(vix, _mm256_add_epi32(_mm256_set1_epi32(ix[0]), _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7))),
        _mm256_cmpeq_epi32(vjx, _mm256_add_epi32(vix, _mm256_set1_epi32(1))));
    return _mm256_movemask_epi8(same) == -1;
}

inline __m256i dense_gray_row(const uint16_t* s, __m256i w) {
    const __m128i bias = _mm_set1_epi16(static_cast<int16_t>(0x8000));
    const __m128i a = _mm_xor_si128(_mm_loadu_si128(reinterpret_cast<const __m128i*>(s)), bias);
    const __m128i b = _mm_xor_si128(_mm_loadu_si128(reinterpret_cast<const __m128i*>(s + 1)), bias);
    const __m256i pairs = _mm256_inserti128_si256(
        _mm256_castsi128_si256(_mm_unpacklo_epi16(a, b)), _mm_unpackhi_epi16(a, b), 1);
    return _mm256_add_epi32(_mm256_madd_epi16(pairs, w), _mm256_set1_epi32(1 << 23));
}

inline __m256i dense_gray_row(const uint8_t* s, __m256i w) {
    const __m128i a = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(s));
    const __m128i b = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(s + 1));
    return _mm256_madd_epi16(_mm256_cvtepu8_epi16(_mm_unpacklo_epi8(a, b)), w);
}

inline void dense_store_gray(__m256i v, uint16_t* dp) {
    _mm_storeu_si128(reinterpret_cast<__m128i*>(dp),
                     _mm_packus_epi32(_mm256_castsi256_si128(v), _mm256_extracti128_si256(v, 1)));
}

inline void dense_store_gray(__m256i v, uint8_t* dp) {
    const __m128i words = _mm_packus_epi32(_mm256_castsi256_si128(v), _mm256_extracti128_si256(v, 1));
    _mm_storel_epi64(reinterpret_cast<__m128i*>(dp), _mm_packus_epi16(words, words));
}

template <typename T>
inline void dense_gray8(const T* s0, const T* s1, T* dp, __m256i fx, __m256i fy) {
    const __m256i w = dense_weights(fx);
    dense_store_gray(dense_vertical(dense_gray_row(s0, w), dense_gray_row(s1, w), fy), dp);
}

template <int G>
inline __m256i dense_rgb_pixels() {
    if constexpr (G == 0) {
        return _mm256_setr_epi32(0, 0, 0, 1, 1, 1, 2, 2);
    } else if constexpr (G == 1) {
        return _mm256_setr_epi32(2, 3, 3, 3, 4, 4, 4, 5);
    } else {
        return _mm256_setr_epi32(5, 5, 6, 6, 6, 7, 7, 7);
    }
}

template <int G>
inline __m256i dense_rgb_row(const uint16_t* s, __m256i w) {
    const __m256i shuf = _mm256_setr_epi8(
        0, 1, 6, 7, 2, 3, 8, 9, 4, 5, 10, 11, 6, 7, 12, 13,
        2, 3, 8, 9, 4, 5, 10, 11, 6, 7, 12, 13, 8, 9, 14, 15);
    const __m256i span = _mm256_inserti128_si256(
        _mm256_castsi128_si256(_mm_loadu_si128(reinterpret_cast<const __m128i*>(s + 8 * G))),
        _mm_loadu_si128(reinterpret_cast<const __m128i*>(s + 8 * G + 3)), 1);
    const __m256i pairs = _mm256_xor_si256(
        _mm256_shuffle_epi8(span, shuf), _mm256_set1_epi16(static_cast<int16_t>(0x8000)));
    return _mm256_add_epi32(_mm256_madd_epi16(pairs, w), _mm256_set1_epi32(1 << 23));
}

template <int G, bool BgrRev>
inline __m256i dense_rgb_row(const uint8_t* s, __m256i w) {
    constexpr int start = (G == 0) ? 0 : ((G == 1) ? (BgrRev ? 6 : 8) : 11);
    __m256i shuf;
    if constexpr (!BgrRev && G < 2) {
        shuf = _mm256_setr_epi8(
            0, -1, 3, -1, 1, -1, 4, -1, 2, -1, 5, -1, 3, -1, 6, -1,
            4, -1, 7, -1, 5, -1, 8, -1, 6, -1, 9, -1, 7, -1, 10, -1);
    } else if constexpr (!BgrRev) {
        shuf = _mm256_setr_epi8(
            5, -1, 8, -1, 6, -1, 9, -1, 7, -1, 10, -1, 8, -1, 11, -1,
            9, -1, 12, -1, 10, -1, 13, -1, 11, -1, 14, -1, 12, -1, 15, -1);
    } else if constexpr (G == 0) {
        shuf = _mm256_setr_epi8(
            2, -1, 5, -1, 1, -1, 4, -1, 0, -1, 3, -1, 5, -1, 8, -1,
            4, -1, 7, -1, 3, -1, 6, -1, 8, -1, 11, -1, 7, -1, 10, -1);
    } else if constexpr (G == 1) {
        shuf = _mm256_setr_epi8(
            0, -1, 3, -1, 5, -1, 8, -1, 4, -1, 7, -1, 3, -1, 6, -1,
            8, -1, 11, -1, 7, -1, 10, -1, 6, -1, 9, -1, 11, -1, 14, -1);
    } else {
        shuf = _mm256_setr_epi8(
            5, -1, 8, -1, 4, -1, 7, -1, 9, -1, 12, -1, 8, -1, 11, -1,
            7, -1, 10, -1, 12, -1, 15, -1, 11, -1, 14, -1, 10, -1, 13, -1);
    }
    const __m128i bytes = _mm_loadu_si128(reinterpret_cast<const __m128i*>(s + start));
    const __m256i span = _mm256_inserti128_si256(_mm256_castsi128_si256(bytes), bytes, 1);
    return _mm256_madd_epi16(_mm256_shuffle_epi8(span, shuf), w);
}

template <bool BgrRev>
inline void dense_store_rgb(__m256i g0, __m256i g1, __m256i g2, uint16_t* dp) {
    const __m256i low = _mm256_permute4x64_epi64(_mm256_packus_epi32(g0, g1), 0xD8);
    const __m128i s16 = _mm_packus_epi32(_mm256_castsi256_si128(g2), _mm256_extracti128_si256(g2, 1));
    if constexpr (!BgrRev) {
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dp), low);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dp + 16), s16);
    } else {
        const __m128i s0 = _mm256_castsi256_si128(low);
        const __m128i s8 = _mm256_extracti128_si256(low, 1);
        const __m128i o0 = _mm_or_si128(
            _mm_shuffle_epi8(s0, _mm_setr_epi8(4, 5, 2, 3, 0, 1, 10, 11, 8, 9, 6, 7, -1, -1, 14, 15)),
            _mm_shuffle_epi8(s8, _mm_setr_epi8(-1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, 0, 1, -1, -1)));
        const __m128i o1 = _mm_or_si128(
            _mm_or_si128(
                _mm_shuffle_epi8(s0, _mm_setr_epi8(12, 13, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1)),
                _mm_shuffle_epi8(s8, _mm_setr_epi8(-1, -1, 6, 7, 4, 5, 2, 3, 12, 13, 10, 11, 8, 9, -1, -1))),
            _mm_shuffle_epi8(s16, _mm_setr_epi8(-1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, 2, 3)));
        const __m128i o2 = _mm_or_si128(
            _mm_shuffle_epi8(s8, _mm_setr_epi8(-1, -1, 14, 15, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1)),
            _mm_shuffle_epi8(s16, _mm_setr_epi8(0, 1, -1, -1, 8, 9, 6, 7, 4, 5, 14, 15, 12, 13, 10, 11)));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dp), o0);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dp + 8), o1);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dp + 16), o2);
    }
}

inline void dense_store_rgb(__m256i g0, __m256i g1, __m256i g2, uint8_t* dp) {
    const __m256i bytes = _mm256_packus_epi16(_mm256_packus_epi32(g0, g1), _mm256_packus_epi32(g2, g2));
    const __m256i ordered = _mm256_permutevar8x32_epi32(bytes, _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7));
    _mm_storeu_si128(reinterpret_cast<__m128i*>(dp), _mm256_castsi256_si128(ordered));
    _mm_storel_epi64(reinterpret_cast<__m128i*>(dp + 16), _mm256_extracti128_si256(ordered, 1));
}

template <int G, typename T, bool BgrRev, bool RowFy>
inline __m256i dense_rgb_group(const T* s0, const T* s1, __m256i w, __m256i fy) {
    const __m256i pixels = dense_rgb_pixels<G>();
    const __m256i wg = _mm256_permutevar8x32_epi32(w, pixels);
    const __m256i fyg = RowFy ? fy : _mm256_permutevar8x32_epi32(fy, pixels);
    if constexpr (std::is_same<T, uint8_t>::value) {
        return dense_vertical(dense_rgb_row<G, BgrRev>(s0, wg), dense_rgb_row<G, BgrRev>(s1, wg), fyg);
    } else {
        return dense_vertical(dense_rgb_row<G>(s0, wg), dense_rgb_row<G>(s1, wg), fyg);
    }
}

template <typename T, bool BgrRev, bool RowFy>
inline void dense_rgb8(const T* s0, const T* s1, T* dp, __m256i fx, __m256i fy) {
    const __m256i w = dense_weights(fx);
    const __m256i g0 = dense_rgb_group<0, T, BgrRev, RowFy>(s0, s1, w, fy);
    const __m256i g1 = dense_rgb_group<1, T, BgrRev, RowFy>(s0, s1, w, fy);
    const __m256i g2 = dense_rgb_group<2, T, BgrRev, RowFy>(s0, s1, w, fy);
    if constexpr (std::is_same<T, uint8_t>::value) {
        dense_store_rgb(g0, g1, g2, dp);
    } else {
        dense_store_rgb<BgrRev>(g0, g1, g2, dp);
    }
}

}

namespace {

template <typename T, bool BgrRev>
void warp_translation_rgb_row(
    const T* r0, const T* r1, T* dst, int64_t rw,
    const int32_t* ix, const int32_t* jx, const uint32_t* fx, const uint8_t* inv_x,
    uint32_t fy, int32_t len_x
) {
    const __m256i v_fy = _mm256_set1_epi32(static_cast<int32_t>(fy));
    const auto one = [&](int64_t ox) {
        T* dp = dst + ox * 3;
        if (inv_x[ox]) {
            dp[0] = 0;
            dp[1] = 0;
            dp[2] = 0;
            return;
        }
        warp_pixel<T, 3, BgrRev>(r0, r1, dp, ix[ox], jx[ox], fx[ox], fy, len_x, ox + 1 < rw);
    };
    int64_t ox = 0;
    for (; ox + 8 <= rw; ox += 8) {
        if (dense_columns(ix + ox, jx + ox, inv_x + ox)) {
            const int64_t first = static_cast<int64_t>(ix[ox]) * 3;
            dense_rgb8<T, BgrRev, true>(r0 + first, r1 + first, dst + ox * 3,
                                        _mm256_loadu_si256(reinterpret_cast<const __m256i*>(fx + ox)), v_fy);
            continue;
        }
        for (int64_t k = ox; k < ox + 8; ++k) {
            one(k);
        }
    }
    for (; ox < rw; ++ox) {
        one(ox);
    }
}

}

void align_warp_translation_rgb_row_avx2(
    const void* row0, const void* row1, bool is_u8, void* out_row, int64_t rw,
    const int32_t* ix, const int32_t* jx, const uint32_t* fx, const uint8_t* inv_x,
    uint32_t fy, bool bgr_rev, int64_t src_w
) {
    const int32_t len_x = static_cast<int32_t>(src_w);
    if (is_u8) {
        const auto* r0 = static_cast<const uint8_t*>(row0);
        const auto* r1 = static_cast<const uint8_t*>(row1);
        auto* dst = static_cast<uint8_t*>(out_row);
        if (bgr_rev) {
            warp_translation_rgb_row<uint8_t, true>(r0, r1, dst, rw, ix, jx, fx, inv_x, fy, len_x);
        } else {
            warp_translation_rgb_row<uint8_t, false>(r0, r1, dst, rw, ix, jx, fx, inv_x, fy, len_x);
        }
    } else {
        const auto* r0 = static_cast<const uint16_t*>(row0);
        const auto* r1 = static_cast<const uint16_t*>(row1);
        auto* dst = static_cast<uint16_t*>(out_row);
        if (bgr_rev) {
            warp_translation_rgb_row<uint16_t, true>(r0, r1, dst, rw, ix, jx, fx, inv_x, fy, len_x);
        } else {
            warp_translation_rgb_row<uint16_t, false>(r0, r1, dst, rw, ix, jx, fx, inv_x, fy, len_x);
        }
    }
}

namespace {

template <typename T>
void warp_translation_gray_row(
    const T* r0, const T* r1, T* dst, int64_t rw,
    const int32_t* ix, const int32_t* jx, const uint32_t* fx, const uint8_t* inv_x, uint32_t fy
) {
    const __m256i v_fy = _mm256_set1_epi32(static_cast<int32_t>(fy));
    const uint32_t gy = 256u - fy;
    const auto one = [&](int64_t ox) {
        if (inv_x[ox]) {
            dst[ox] = 0;
            return;
        }
        const uint32_t fxx = fx[ox];
        const uint32_t gxx = 256u - fxx;
        const uint32_t top = static_cast<uint32_t>(r0[ix[ox]]) * gxx + static_cast<uint32_t>(r0[jx[ox]]) * fxx;
        const uint32_t bot = static_cast<uint32_t>(r1[ix[ox]]) * gxx + static_cast<uint32_t>(r1[jx[ox]]) * fxx;
        dst[ox] = static_cast<T>((top * gy + bot * fy) >> 16u);
    };
    int64_t ox = 0;
    for (; ox + 8 <= rw; ox += 8) {
        if (dense_columns(ix + ox, jx + ox, inv_x + ox)) {
            dense_gray8<T>(r0 + ix[ox], r1 + ix[ox], dst + ox,
                           _mm256_loadu_si256(reinterpret_cast<const __m256i*>(fx + ox)), v_fy);
            continue;
        }
        for (int64_t k = ox; k < ox + 8; ++k) {
            one(k);
        }
    }
    for (; ox < rw; ++ox) {
        one(ox);
    }
}

}

void align_warp_translation_gray_row_avx2(
    const void* row0, const void* row1, bool is_u8, void* out_row, int64_t rw,
    const int32_t* ix, const int32_t* jx, const uint32_t* fx, const uint8_t* inv_x,
    uint32_t fy
) {
    if (is_u8) {
        warp_translation_gray_row<uint8_t>(
            static_cast<const uint8_t*>(row0), static_cast<const uint8_t*>(row1),
            static_cast<uint8_t*>(out_row), rw, ix, jx, fx, inv_x, fy);
    } else {
        warp_translation_gray_row<uint16_t>(
            static_cast<const uint16_t*>(row0), static_cast<const uint16_t*>(row1),
            static_cast<uint16_t*>(out_row), rw, ix, jx, fx, inv_x, fy);
    }
}

void align_refine_dense_row_avx2(
    const uint16_t* a_row, const uint16_t* b_row0, const uint16_t* b_row1,
    const int32_t* weights, int64_t count, uint32_t fy, int64_t* sum, int64_t* sq
) {
    const __m256i bias = _mm256_set1_epi16(static_cast<int16_t>(0x8000));
    const __m256i unbias = _mm256_set1_epi32(1 << 23);
    const __m256i v_fy = _mm256_set1_epi32(static_cast<int32_t>(fy));
    __m256i v_sum = _mm256_setzero_si256();
    __m256i v_sq_even = _mm256_setzero_si256();
    __m256i v_sq_odd = _mm256_setzero_si256();
    for (int64_t k = 0; k + 8 <= count; k += 8) {
        const auto pairs = [k](const uint16_t* row) {
            const __m256i left = _mm256_cvtepu16_epi32(
                _mm_loadu_si128(reinterpret_cast<const __m128i*>(row + k)));
            const __m256i right = _mm256_cvtepu16_epi32(
                _mm_loadu_si128(reinterpret_cast<const __m128i*>(row + k + 1)));
            return _mm256_or_si256(left, _mm256_slli_epi32(right, 16));
        };
        const __m256i w = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(weights + k));
        const __m256i top = _mm256_add_epi32(
            _mm256_madd_epi16(_mm256_xor_si256(pairs(b_row0), bias), w), unbias);
        const __m256i bot = _mm256_add_epi32(
            _mm256_madd_epi16(_mm256_xor_si256(pairs(b_row1), bias), w), unbias);
        const __m256i val = _mm256_srli_epi32(
            _mm256_add_epi32(_mm256_slli_epi32(top, 8),
                             _mm256_mullo_epi32(_mm256_sub_epi32(bot, top), v_fy)), 16);
        const __m256i ref = _mm256_cvtepu16_epi32(
            _mm_loadu_si128(reinterpret_cast<const __m128i*>(a_row + k)));
        const __m256i diff = _mm256_sub_epi32(ref, val);
        v_sum = _mm256_add_epi32(v_sum, diff);
        const __m256i diff_odd = _mm256_srli_epi64(diff, 32);
        v_sq_even = _mm256_add_epi64(v_sq_even, _mm256_mul_epi32(diff, diff));
        v_sq_odd = _mm256_add_epi64(v_sq_odd, _mm256_mul_epi32(diff_odd, diff_odd));
    }
    alignas(32) int32_t red_sum[8];
    alignas(32) int64_t red_sq[4];
    _mm256_store_si256(reinterpret_cast<__m256i*>(red_sum), v_sum);
    _mm256_store_si256(reinterpret_cast<__m256i*>(red_sq), _mm256_add_epi64(v_sq_even, v_sq_odd));
    int64_t total = 0;
    for (int m = 0; m < 8; ++m) {
        total += red_sum[m];
    }
    *sum += total;
    *sq += red_sq[0] + red_sq[1] + red_sq[2] + red_sq[3];
}

void align_valid_mask_row_avx2(
    uint8_t* mr, int64_t w,
    float cx, float p08, float p18, float tx, float ty, float v_dy, float u_dy,
    float wf, float hf
) {
    const __m256 v_cx = _mm256_set1_ps(cx);
    const __m256 v_p08 = _mm256_set1_ps(p08);
    const __m256 v_p18 = _mm256_set1_ps(p18);
    const __m256 v_tx = _mm256_set1_ps(tx);
    const __m256 v_ty = _mm256_set1_ps(ty);
    const __m256 v_vdy = _mm256_set1_ps(v_dy);
    const __m256 v_udy = _mm256_set1_ps(u_dy);
    const __m256 v_wf = _mm256_set1_ps(wf);
    const __m256 v_hf = _mm256_set1_ps(hf);
    const __m256 v_zero = _mm256_setzero_ps();
    const __m256 v_step = _mm256_set1_ps(8.0f);
    const __m256i v_one = _mm256_set1_epi32(1);
    __m256 vx = _mm256_setr_ps(0.0f, 1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f, 7.0f);

    int64_t x = 0;
    for (; x + 8 <= w; x += 8) {
        const __m256 dx = _mm256_sub_ps(vx, v_cx);
        const __m256 v = _mm256_add_ps(_mm256_sub_ps(v_vdy, _mm256_mul_ps(dx, v_p08)), v_ty);
        const __m256 u = _mm256_add_ps(_mm256_add_ps(_mm256_mul_ps(dx, v_p18), v_udy), v_tx);
        const __m256 ok_u = _mm256_and_ps(
            _mm256_cmp_ps(u, v_zero, _CMP_GE_OQ), _mm256_cmp_ps(u, v_wf, _CMP_LT_OQ));
        const __m256 ok_v = _mm256_and_ps(
            _mm256_cmp_ps(v, v_zero, _CMP_GE_OQ), _mm256_cmp_ps(v, v_hf, _CMP_LT_OQ));
        const __m256i bits = _mm256_and_si256(
            _mm256_castps_si256(_mm256_and_ps(ok_u, ok_v)), v_one);
        const __m256i p16 = _mm256_permute4x64_epi64(_mm256_packs_epi32(bits, bits), 0xD8);
        const __m128i lo16 = _mm256_castsi256_si128(p16);
        _mm_storel_epi64(reinterpret_cast<__m128i*>(mr + x), _mm_packus_epi16(lo16, lo16));
        vx = _mm256_add_ps(vx, v_step);
    }
    for (; x < w; ++x) {
        const float dx_ = static_cast<float>(x) - cx;
        const float v = (v_dy - (dx_ * p08)) + ty;
        const float u = ((dx_ * p18) + u_dy) + tx;
        mr[x] = (u >= 0.0f && u < wf && v >= 0.0f && v < hf) ? 1 : 0;
    }
}

void align_gray16_rgb_row_avx2(
    const void* src, bool is_u8, uint16_t* dst, int64_t w, int64_t src_px_stride
) {
    int64_t x = 0;
    if (is_u8) {
        const uint8_t* sr = static_cast<const uint8_t*>(src);
        if (src_px_stride == 4) {
            const __m256i m8 = _mm256_set1_epi32(0xFF);
            for (; x + 8 <= w; x += 8) {
                const __m256i px = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sr + x * 4));
                const __m256i r = _mm256_and_si256(px, m8);
                const __m256i g = _mm256_and_si256(_mm256_srli_epi32(px, 8), m8);
                const __m256i b = _mm256_and_si256(_mm256_srli_epi32(px, 16), m8);
                const __m256i q = div3_epu32_avx2(_mm256_add_epi32(_mm256_add_epi32(r, g), b));
                store_u32x8_as_u16(_mm256_slli_epi32(q, 8), dst + x);
            }
        } else {
            const __m128i shuf_r = _mm_setr_epi8(0, -1, -1, -1, 3, -1, -1, -1, 6, -1, -1, -1, 9, -1, -1, -1);
            const __m128i shuf_g = _mm_setr_epi8(1, -1, -1, -1, 4, -1, -1, -1, 7, -1, -1, -1, 10, -1, -1, -1);
            const __m128i shuf_b = _mm_setr_epi8(2, -1, -1, -1, 5, -1, -1, -1, 8, -1, -1, -1, 11, -1, -1, -1);
            for (; x + 10 <= w; x += 8) {
                const uint8_t* p = sr + x * 3;
                const __m128i a = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p));
                const __m128i b = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p + 12));
                const __m256i vr = _mm256_set_m128i(_mm_shuffle_epi8(b, shuf_r), _mm_shuffle_epi8(a, shuf_r));
                const __m256i vg = _mm256_set_m128i(_mm_shuffle_epi8(b, shuf_g), _mm_shuffle_epi8(a, shuf_g));
                const __m256i vb = _mm256_set_m128i(_mm_shuffle_epi8(b, shuf_b), _mm_shuffle_epi8(a, shuf_b));
                const __m256i q = div3_epu32_avx2(_mm256_add_epi32(_mm256_add_epi32(vr, vg), vb));
                store_u32x8_as_u16(_mm256_slli_epi32(q, 8), dst + x);
            }
        }
        for (; x < w; ++x) {
            const uint8_t* p = sr + x * src_px_stride;
            const uint32_t sum = static_cast<uint32_t>(p[0]) + p[1] + p[2];
            dst[x] = static_cast<uint16_t>((sum / 3u) << 8u);
        }
        return;
    }

    const uint16_t* sr = static_cast<const uint16_t*>(src);
    if (src_px_stride == 4) {
        const __m256i m16 = _mm256_set1_epi32(0xFFFF);
        const __m128i shuf_b = _mm_setr_epi8(
            4, 5, -1, -1, 12, 13, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1);
        for (; x + 4 <= w; x += 4) {
            const uint16_t* p = sr + x * 4;
            const __m256i raw = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p));
            const __m128i lo = _mm256_castsi256_si128(raw);
            const __m128i hi = _mm256_extracti128_si256(raw, 1);
            const __m128i rg = _mm_castps_si128(_mm_shuffle_ps(
                _mm_castsi128_ps(lo), _mm_castsi128_ps(hi), 0x88));
            const __m128i ba = _mm_castps_si128(_mm_shuffle_ps(
                _mm_castsi128_ps(lo), _mm_castsi128_ps(hi), 0xDD));
            const __m128i r = _mm_and_si128(rg, _mm256_castsi256_si128(m16));
            const __m128i g = _mm_srli_epi32(rg, 16);
            const __m128i b = _mm_and_si128(ba, _mm256_castsi256_si128(m16));
            const __m128i sum = _mm_add_epi32(_mm_add_epi32(r, g), b);
            const __m128i vm = _mm_set1_epi32(static_cast<int32_t>(kDiv3Magic));
            const __m128i qe = _mm_srli_epi64(_mm_mul_epu32(sum, vm), 33);
            const __m128i qo = _mm_srli_epi32(_mm_mul_epu32(_mm_srli_epi64(sum, 32), vm), 1);
            const __m128i q = _mm_blend_epi32(qe, qo, 0xA);
            _mm_storel_epi64(reinterpret_cast<__m128i*>(dst + x), _mm_packus_epi32(q, q));
        }
        (void)shuf_b;
    } else {
        const __m128i z = _mm_setzero_si128();
        const __m128i sr0 = _mm_setr_epi8(0, 1, -1, -1, 6, 7, -1, -1, 12, 13, -1, -1, -1, -1, -1, -1);
        const __m128i sg0 = _mm_setr_epi8(2, 3, -1, -1, 8, 9, -1, -1, 14, 15, -1, -1, -1, -1, -1, -1);
        const __m128i sb0 = _mm_setr_epi8(4, 5, -1, -1, 10, 11, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1);
        const __m128i px3_r = _mm_setr_epi8(-1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, 2, 3, -1, -1);
        const __m128i px3_g = _mm_setr_epi8(-1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, 4, 5, -1, -1);
        const __m128i px23_b = _mm_setr_epi8(-1, -1, -1, -1, -1, -1, -1, -1, 0, 1, -1, -1, 6, 7, -1, -1);
        const __m128i vm = _mm_set1_epi32(static_cast<int32_t>(kDiv3Magic));
        (void)z;
        for (; x + 4 <= w; x += 4) {
            const uint16_t* p = sr + x * 3;
            const __m128i a = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p));
            const __m128i b = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(p + 8));
            const __m128i vr = _mm_or_si128(_mm_shuffle_epi8(a, sr0), _mm_shuffle_epi8(b, px3_r));
            const __m128i vg = _mm_or_si128(_mm_shuffle_epi8(a, sg0), _mm_shuffle_epi8(b, px3_g));
            const __m128i vb = _mm_or_si128(_mm_shuffle_epi8(a, sb0), _mm_shuffle_epi8(b, px23_b));
            const __m128i sum = _mm_add_epi32(_mm_add_epi32(vr, vg), vb);
            const __m128i qe = _mm_srli_epi64(_mm_mul_epu32(sum, vm), 33);
            const __m128i qo = _mm_srli_epi32(_mm_mul_epu32(_mm_srli_epi64(sum, 32), vm), 1);
            const __m128i q = _mm_blend_epi32(qe, qo, 0xA);
            _mm_storel_epi64(reinterpret_cast<__m128i*>(dst + x), _mm_packus_epi32(q, q));
        }
    }
    for (; x < w; ++x) {
        const uint16_t* p = sr + x * src_px_stride;
        const uint32_t sum = static_cast<uint32_t>(p[0]) + p[1] + p[2];
        dst[x] = static_cast<uint16_t>(sum / 3u);
    }
}

void align_down_half_vert_row_avx2(
    const uint16_t* r0, const uint16_t* r1, const uint16_t* r2, const uint16_t* r3,
    uint32_t* scratch, int64_t w
) {
    const __m256i vw0 = _mm256_set1_epi32(static_cast<int32_t>(kAlignDownW0));
    const __m256i vw1 = _mm256_set1_epi32(static_cast<int32_t>(kAlignDownW1));
    const __m256i vw2 = _mm256_set1_epi32(static_cast<int32_t>(kAlignDownW2));
    const __m256i vw3 = _mm256_set1_epi32(static_cast<int32_t>(kAlignDownW3));
    int64_t x = 0;
    for (; x + 8 <= w; x += 8) {
        const __m256i u0 = _mm256_cvtepu16_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(r0 + x)));
        const __m256i u1 = _mm256_cvtepu16_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(r1 + x)));
        const __m256i u2 = _mm256_cvtepu16_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(r2 + x)));
        const __m256i u3 = _mm256_cvtepu16_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(r3 + x)));
        const __m256i t0 = _mm256_mullo_epi32(u0, vw0);
        const __m256i t1 = _mm256_mullo_epi32(u1, vw1);
        const __m256i t2 = _mm256_mullo_epi32(u2, vw2);
        const __m256i t3 = _mm256_mullo_epi32(u3, vw3);
        const __m256i sum = _mm256_add_epi32(_mm256_add_epi32(t0, t1), _mm256_add_epi32(t2, t3));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(scratch + x), div115_round_epu32_avx2(sum));
    }
    for (; x < w; ++x) {
        const uint32_t v = static_cast<uint32_t>(r0[x]) * kAlignDownW0
                         + static_cast<uint32_t>(r1[x]) * kAlignDownW1
                         + static_cast<uint32_t>(r2[x]) * kAlignDownW2
                         + static_cast<uint32_t>(r3[x]) * kAlignDownW3;
        scratch[x] = (v + 57u) / 115u;
    }
}

void align_down_half_horiz_row_avx2(
    const uint32_t* scratch, uint16_t* out, int64_t ow, int64_t w
) {
    if (ow <= 0) {
        return;
    }
    auto clamp_idx = [w](int64_t idx) -> int64_t {
        return idx < 0 ? 0 : (idx >= w ? w - 1 : idx);
    };
    {
        const uint32_t v = scratch[0] * kAlignDownW0
                         + scratch[0] * kAlignDownW1
                         + scratch[clamp_idx(1)] * kAlignDownW2
                         + scratch[clamp_idx(2)] * kAlignDownW3;
        out[0] = static_cast<uint16_t>((v + 57u) / 115u);
    }
    const __m256i vw0 = _mm256_set1_epi32(static_cast<int32_t>(kAlignDownW0));
    const __m256i vw1 = _mm256_set1_epi32(static_cast<int32_t>(kAlignDownW1));
    const __m256i vw2 = _mm256_set1_epi32(static_cast<int32_t>(kAlignDownW2));
    const __m256i vw3 = _mm256_set1_epi32(static_cast<int32_t>(kAlignDownW3));
    int64_t ox = 1;
    for (; ox + 8 <= ow && (2 * ox + 16 < w); ox += 8) {
        const uint32_t* sp = scratch + (2 * ox - 1);
        const __m256 v0 = _mm256_loadu_ps(reinterpret_cast<const float*>(sp));
        const __m256 v1 = _mm256_loadu_ps(reinterpret_cast<const float*>(sp + 8));
        const __m256 v2 = _mm256_loadu_ps(reinterpret_cast<const float*>(sp + 2));
        const __m256 v3 = _mm256_loadu_ps(reinterpret_cast<const float*>(sp + 10));
        const __m256i sx0 = _mm256_permute4x64_epi64(
            _mm256_castps_si256(_mm256_shuffle_ps(v0, v1, 0x88)), 0xD8);
        const __m256i sx1 = _mm256_permute4x64_epi64(
            _mm256_castps_si256(_mm256_shuffle_ps(v0, v1, 0xDD)), 0xD8);
        const __m256i sx2 = _mm256_permute4x64_epi64(
            _mm256_castps_si256(_mm256_shuffle_ps(v2, v3, 0x88)), 0xD8);
        const __m256i sx3 = _mm256_permute4x64_epi64(
            _mm256_castps_si256(_mm256_shuffle_ps(v2, v3, 0xDD)), 0xD8);
        const __m256i sum = _mm256_add_epi32(
            _mm256_add_epi32(_mm256_mullo_epi32(sx0, vw0), _mm256_mullo_epi32(sx1, vw1)),
            _mm256_add_epi32(_mm256_mullo_epi32(sx2, vw2), _mm256_mullo_epi32(sx3, vw3)));
        store_u32x8_as_u16(div115_round_epu32_avx2(sum), out + ox);
    }
    for (; ox < ow; ++ox) {
        const uint32_t v = scratch[clamp_idx(2 * ox - 1)] * kAlignDownW0
                         + scratch[clamp_idx(2 * ox)] * kAlignDownW1
                         + scratch[clamp_idx(2 * ox + 1)] * kAlignDownW2
                         + scratch[clamp_idx(2 * ox + 2)] * kAlignDownW3;
        out[ox] = static_cast<uint16_t>((v + 57u) / 115u);
    }
}

void align_fast_downsize_u16_row_avx2(
    const uint16_t* r0, const uint16_t* r1, uint16_t* dst, int64_t ow, int64_t w
) {
    const __m256i m16 = _mm256_set1_epi32(0xFFFF);
    const __m256i v2 = _mm256_set1_epi32(2);
    int64_t ox = 0;
    for (; ox + 8 <= ow && (2 * ox + 16 <= w); ox += 8) {
        const __m256i p0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(r0 + 2 * ox));
        const __m256i p1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(r1 + 2 * ox));
        const __m256i s0 = _mm256_add_epi32(_mm256_and_si256(p0, m16), _mm256_srli_epi32(p0, 16));
        const __m256i s1 = _mm256_add_epi32(_mm256_and_si256(p1, m16), _mm256_srli_epi32(p1, 16));
        const __m256i avg = _mm256_srli_epi32(_mm256_add_epi32(_mm256_add_epi32(s0, s1), v2), 2);
        store_u32x8_as_u16(avg, dst + ox);
    }
    for (; ox < ow; ++ox) {
        const int64_t x0 = 2 * ox;
        const int64_t x1 = (x0 + 1 < w) ? (x0 + 1) : (w - 1);
        dst[ox] = static_cast<uint16_t>(
            (static_cast<uint32_t>(r0[x0]) + r0[x1] + r1[x0] + r1[x1] + 2u) >> 2u);
    }
}

namespace {

template <typename T, int Channels, bool BgrRev>
void warp_alignment_row(
    const T* img, int64_t img_s0, int64_t img_w, T* out_row,
    int64_t src_h, int64_t src_w, int64_t src_y0, int64_t x_off, int64_t rw,
    float cx, float p08, float p18, float tx, float ty, float v_dy, float u_dy
) {
    const float wf = static_cast<float>(static_cast<int32_t>(src_w));
    const float hf = static_cast<float>(static_cast<int32_t>(src_h));
    const float w_m1 = static_cast<float>(static_cast<int32_t>(src_w) - 1);
    const float h_m1 = static_cast<float>(static_cast<int32_t>(src_h) - 1);
    const float u_clamp = wf - kAlignClampEdge;
    const float v_clamp = hf - kAlignClampEdge;

    const __m256 v_cx = _mm256_set1_ps(cx);
    const __m256 v_p08 = _mm256_set1_ps(p08);
    const __m256 v_p18 = _mm256_set1_ps(p18);
    const __m256 v_tx = _mm256_set1_ps(tx);
    const __m256 v_ty = _mm256_set1_ps(ty);
    const __m256 v_vdy = _mm256_set1_ps(v_dy);
    const __m256 v_udy = _mm256_set1_ps(u_dy);
    const __m256 v_zero = _mm256_setzero_ps();
    const __m256 v_wf = _mm256_set1_ps(wf);
    const __m256 v_hf = _mm256_set1_ps(hf);
    const __m256 v_wm1 = _mm256_set1_ps(w_m1);
    const __m256 v_hm1 = _mm256_set1_ps(h_m1);
    const __m256 v_uc = _mm256_set1_ps(u_clamp);
    const __m256 v_vc = _mm256_set1_ps(v_clamp);
    const __m256 v_256 = _mm256_set1_ps(256.0f);
    const __m256 v_step = _mm256_set1_ps(8.0f);
    const __m256i vi_zero = _mm256_setzero_si256();
    const __m256i vi_one = _mm256_set1_epi32(1);
    const __m256i vi_wm1 = _mm256_set1_epi32(static_cast<int32_t>(src_w - 1));
    const __m256i vi_hm1 = _mm256_set1_epi32(static_cast<int32_t>(src_h - 1));

    const float x0_f = static_cast<float>(x_off);
    __m256 vx = _mm256_add_ps(
        _mm256_set1_ps(x0_f),
        _mm256_setr_ps(0.0f, 1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f, 7.0f));

    alignas(32) int32_t ix_buf[8], jx_buf[8], iy_buf[8], jy_buf[8];
    alignas(32) uint32_t fx_buf[8], fy_buf[8];
    const int32_t readable_w = static_cast<int32_t>(std::min(img_w, src_w));

    int64_t ox = 0;
    for (; ox + 8 <= rw; ox += 8) {
        const __m256 dx = _mm256_sub_ps(vx, v_cx);
        const __m256 v = _mm256_add_ps(_mm256_sub_ps(v_vdy, _mm256_mul_ps(dx, v_p08)), v_ty);
        const __m256 u = _mm256_add_ps(_mm256_add_ps(_mm256_mul_ps(dx, v_p18), v_udy), v_tx);

        const __m256 inv_u = _mm256_or_ps(_mm256_cmp_ps(u, v_wf, _CMP_GE_OQ), _mm256_cmp_ps(u, v_zero, _CMP_LT_OQ));
        const __m256 inv_v = _mm256_or_ps(_mm256_cmp_ps(v, v_hf, _CMP_GE_OQ), _mm256_cmp_ps(v, v_zero, _CMP_LT_OQ));
        const int inv_mask = _mm256_movemask_ps(_mm256_or_ps(inv_u, inv_v));

        vx = _mm256_add_ps(vx, v_step);
        if (inv_mask == 0xFF) {
            std::memset(out_row + ox * Channels, 0, sizeof(T) * 8u * Channels);
            continue;
        }

        __m256 uc = _mm256_blendv_ps(u, v_uc, _mm256_cmp_ps(u, v_wm1, _CMP_GE_OQ));
        uc = _mm256_blendv_ps(uc, v_zero, _mm256_cmp_ps(uc, v_zero, _CMP_LT_OQ));
        const __m256i uidx = _mm256_cvttps_epi32(uc);
        const __m256i ufx = _mm256_cvttps_epi32(
            _mm256_mul_ps(_mm256_sub_ps(uc, _mm256_cvtepi32_ps(uidx)), v_256));
        const __m256i uix = _mm256_min_epi32(_mm256_max_epi32(uidx, vi_zero), vi_wm1);
        const __m256i ujx = _mm256_min_epi32(_mm256_max_epi32(_mm256_add_epi32(uidx, vi_one), vi_zero), vi_wm1);

        __m256 vc = _mm256_blendv_ps(v, v_vc, _mm256_cmp_ps(v, v_hm1, _CMP_GE_OQ));
        vc = _mm256_blendv_ps(vc, v_zero, _mm256_cmp_ps(vc, v_zero, _CMP_LT_OQ));
        const __m256i vidx = _mm256_cvttps_epi32(vc);
        const __m256i vfy = _mm256_cvttps_epi32(
            _mm256_mul_ps(_mm256_sub_ps(vc, _mm256_cvtepi32_ps(vidx)), v_256));
        const __m256i viy = _mm256_min_epi32(_mm256_max_epi32(vidx, vi_zero), vi_hm1);
        const __m256i vjy = _mm256_min_epi32(_mm256_max_epi32(_mm256_add_epi32(vidx, vi_one), vi_zero), vi_hm1);

        if (inv_mask == 0 && lane0_epi32(uix) + 8 < readable_w && dense_chunk(uix, ujx, viy, vjy)) {
            const int64_t first = static_cast<int64_t>(lane0_epi32(uix)) * Channels;
            const T* s0 = img + (static_cast<int64_t>(lane0_epi32(viy)) - src_y0) * img_s0 + first;
            const T* s1 = img + (static_cast<int64_t>(lane0_epi32(vjy)) - src_y0) * img_s0 + first;
            if constexpr (Channels == 1) {
                dense_gray8<T>(s0, s1, out_row + ox, ufx, vfy);
            } else {
                dense_rgb8<T, BgrRev, false>(s0, s1, out_row + ox * 3, ufx, vfy);
            }
            continue;
        }

        _mm256_store_si256(reinterpret_cast<__m256i*>(ix_buf), uix);
        _mm256_store_si256(reinterpret_cast<__m256i*>(jx_buf), ujx);
        _mm256_store_si256(reinterpret_cast<__m256i*>(iy_buf), viy);
        _mm256_store_si256(reinterpret_cast<__m256i*>(jy_buf), vjy);
        _mm256_store_si256(reinterpret_cast<__m256i*>(fx_buf), ufx);
        _mm256_store_si256(reinterpret_cast<__m256i*>(fy_buf), vfy);
        warp_chunk_8<T, Channels, BgrRev>(img, img_s0, src_y0, out_row, ox, ix_buf, jx_buf, iy_buf, jy_buf,
                                          fx_buf, fy_buf, inv_mask, readable_w, ox + 8 < rw);
    }

    auto clamp_i32 = [](int32_t v, int32_t hi) -> int32_t {
        return v < 0 ? 0 : (v > hi ? hi : v);
    };
    const int32_t len_x = static_cast<int32_t>(src_w);
    const int32_t len_y = static_cast<int32_t>(src_h);
    for (; ox < rw; ++ox) {
        const float dx_ = static_cast<float>(x_off + ox) - cx;
        const float v = (v_dy - (dx_ * p08)) + ty;
        const float u = ((dx_ * p18) + u_dy) + tx;
        const bool invalid = (u >= wf || u < 0.0f || v >= hf || v < 0.0f);
        if (invalid) {
            for (int c = 0; c < Channels; ++c) {
                out_row[ox * Channels + c] = 0;
            }
            continue;
        }
        float uc = (u >= w_m1) ? u_clamp : u;
        if (uc < 0.0f) uc = 0.0f;
        const int32_t uidx = static_cast<int32_t>(uc);
        const uint32_t fxx = static_cast<uint32_t>((uc - static_cast<float>(uidx)) * 256.0f);
        const uint32_t gxx = 256u - fxx;
        const int64_t ixx = static_cast<int64_t>(clamp_i32(uidx, len_x - 1)) * Channels;
        const int64_t jxx = static_cast<int64_t>(clamp_i32(uidx + 1, len_x - 1)) * Channels;

        float vc = (v >= h_m1) ? v_clamp : v;
        if (vc < 0.0f) vc = 0.0f;
        const int32_t vidx = static_cast<int32_t>(vc);
        const uint32_t fyy = static_cast<uint32_t>((vc - static_cast<float>(vidx)) * 256.0f);
        const uint32_t gyy = 256u - fyy;
        const T* r0 = img + (static_cast<int64_t>(clamp_i32(vidx, len_y - 1)) - src_y0) * img_s0;
        const T* r1 = img + (static_cast<int64_t>(clamp_i32(vidx + 1, len_y - 1)) - src_y0) * img_s0;

        for (int c = 0; c < Channels; ++c) {
            const int sc = (BgrRev && Channels == 3) ? (2 - c) : c;
            const uint32_t top = static_cast<uint32_t>(r0[ixx + sc]) * gxx + static_cast<uint32_t>(r0[jxx + sc]) * fxx;
            const uint32_t bot = static_cast<uint32_t>(r1[ixx + sc]) * gxx + static_cast<uint32_t>(r1[jxx + sc]) * fxx;
            out_row[ox * Channels + c] = static_cast<T>((top * gyy + bot * fyy) >> 16u);
        }
    }
}

}

void align_warp_alignment_row_avx2(
    const void* img_data, int64_t img_s0, int64_t img_w, bool is_u8,
    void* out_row, int64_t src_h, int64_t src_w, int64_t src_y0, int64_t x_off, int64_t rw,
    int64_t channels, bool bgr_rev,
    float cx, float p08, float p18, float tx, float ty, float v_dy, float u_dy
) {
    const auto run = [&](auto* src, auto* dst, auto row) {
        row(src, img_s0, img_w, dst, src_h, src_w, src_y0, x_off, rw, cx, p08, p18, tx, ty, v_dy, u_dy);
    };
    if (is_u8) {
        const auto* src = static_cast<const uint8_t*>(img_data);
        auto* dst = static_cast<uint8_t*>(out_row);
        if (channels == 1) {
            run(src, dst, warp_alignment_row<uint8_t, 1, false>);
        } else if (bgr_rev) {
            run(src, dst, warp_alignment_row<uint8_t, 3, true>);
        } else {
            run(src, dst, warp_alignment_row<uint8_t, 3, false>);
        }
    } else {
        const auto* src = static_cast<const uint16_t*>(img_data);
        auto* dst = static_cast<uint16_t*>(out_row);
        if (channels == 1) {
            run(src, dst, warp_alignment_row<uint16_t, 1, false>);
        } else if (bgr_rev) {
            run(src, dst, warp_alignment_row<uint16_t, 3, true>);
        } else {
            run(src, dst, warp_alignment_row<uint16_t, 3, false>);
        }
    }
}

namespace {

inline void score_block_packed_avx2(
    const uint16_t* rb, int64_t ref_sy,
    const uint16_t* bb, int64_t b_sy, int64_t h, int64_t w,
    const float* xs, int64_t nxx, const float* ys, int64_t nyy,
    float tx_k, float ty_k, float cx_k, float cy_k,
    float p08_k, float p0c_k, float p18_k, float p1c_k,
    int64_t& out_sum, int64_t& out_sq, int64_t& out_cnt
) {
    const int32_t len_x = static_cast<int32_t>(w);
    const int32_t len_y = static_cast<int32_t>(h);
    const float wf = static_cast<float>(len_x);
    const float hf = static_cast<float>(len_y);
    const float w_m1 = static_cast<float>(len_x - 1);
    const float h_m1 = static_cast<float>(len_y - 1);
    const float u_clamp = wf - kAlignClampEdge;
    const float v_clamp = hf - kAlignClampEdge;

    const __m256 v_cx = _mm256_set1_ps(cx_k);
    const __m256 v_p08 = _mm256_set1_ps(p08_k);
    const __m256 v_p18 = _mm256_set1_ps(p18_k);
    const __m256 v_tx = _mm256_set1_ps(tx_k);
    const __m256 v_ty = _mm256_set1_ps(ty_k);
    const __m256 v_zero = _mm256_setzero_ps();
    const __m256 v_wf = _mm256_set1_ps(wf);
    const __m256 v_hf = _mm256_set1_ps(hf);
    const __m256 v_wm1 = _mm256_set1_ps(w_m1);
    const __m256 v_hm1 = _mm256_set1_ps(h_m1);
    const __m256 v_uc = _mm256_set1_ps(u_clamp);
    const __m256 v_vc = _mm256_set1_ps(v_clamp);
    const __m256 v_256 = _mm256_set1_ps(256.0f);
    const __m256i vi_zero = _mm256_setzero_si256();
    const __m256i vi_one = _mm256_set1_epi32(1);
    const __m256i vi_256 = _mm256_set1_epi32(256);
    const __m256i vi_wm1 = _mm256_set1_epi32(len_x - 1);
    const __m256i vi_hm1 = _mm256_set1_epi32(len_y - 1);

    __m256i v_sum_lo = _mm256_setzero_si256();
    __m256i v_sum_hi = _mm256_setzero_si256();
    __m256i v_sq_lo = _mm256_setzero_si256();
    __m256i v_sq_hi = _mm256_setzero_si256();
    int64_t scalar_sum = 0;
    int64_t scalar_sq = 0;
    int64_t acc_cnt = 0;

    alignas(32) int32_t ix_buf[8], jx_buf[8], iy_buf[8], jy_buf[8];
    alignas(32) int32_t fx_buf[8], fy_buf[8], a0_buf[8], a1_buf[8], b0_buf[8], b1_buf[8];

    auto clamp_i32 = [](int32_t v, int32_t hi) -> int32_t {
        return v < 0 ? 0 : (v > hi ? hi : v);
    };

    for (int64_t iy_i = 0; iy_i < nyy; ++iy_i) {
        const float dy_ = ys[iy_i] - cy_k;
        const float v_dy = dy_ * p1c_k;
        const float u_dy = dy_ * p0c_k;
        const __m256 v_vdy = _mm256_set1_ps(v_dy);
        const __m256 v_udy = _mm256_set1_ps(u_dy);
        const uint16_t* rrow = rb + iy_i * ref_sy;

        int64_t ix_i = 0;
        for (; ix_i + 8 <= nxx; ix_i += 8) {
            const __m256 dx_ = _mm256_sub_ps(_mm256_loadu_ps(xs + ix_i), v_cx);
            const __m256 v = _mm256_add_ps(_mm256_sub_ps(v_vdy, _mm256_mul_ps(dx_, v_p08)), v_ty);
            const __m256 u = _mm256_add_ps(_mm256_add_ps(_mm256_mul_ps(dx_, v_p18), v_udy), v_tx);

            const __m256 ok_u = _mm256_and_ps(
                _mm256_cmp_ps(u, v_zero, _CMP_GE_OQ), _mm256_cmp_ps(u, v_wf, _CMP_LT_OQ));
            const __m256 ok_v = _mm256_and_ps(
                _mm256_cmp_ps(v, v_zero, _CMP_GE_OQ), _mm256_cmp_ps(v, v_hf, _CMP_LT_OQ));
            const int valid_mask = _mm256_movemask_ps(_mm256_and_ps(ok_u, ok_v));
            if (valid_mask == 0) {
                continue;
            }

            __m256 uc = _mm256_blendv_ps(u, v_uc, _mm256_cmp_ps(u, v_wm1, _CMP_GE_OQ));
            uc = _mm256_blendv_ps(uc, v_zero, _mm256_cmp_ps(uc, v_zero, _CMP_LT_OQ));
            const __m256i uidx = _mm256_cvttps_epi32(uc);
            const __m256i vfx = _mm256_cvttps_epi32(
                _mm256_mul_ps(_mm256_sub_ps(uc, _mm256_cvtepi32_ps(uidx)), v_256));
            const __m256i vix = _mm256_min_epi32(_mm256_max_epi32(uidx, vi_zero), vi_wm1);
            const __m256i vjx = _mm256_min_epi32(_mm256_max_epi32(_mm256_add_epi32(uidx, vi_one), vi_zero), vi_wm1);

            __m256 vc = _mm256_blendv_ps(v, v_vc, _mm256_cmp_ps(v, v_hm1, _CMP_GE_OQ));
            vc = _mm256_blendv_ps(vc, v_zero, _mm256_cmp_ps(vc, v_zero, _CMP_LT_OQ));
            const __m256i vidx = _mm256_cvttps_epi32(vc);
            const __m256i vfy = _mm256_cvttps_epi32(
                _mm256_mul_ps(_mm256_sub_ps(vc, _mm256_cvtepi32_ps(vidx)), v_256));
            const __m256i viy = _mm256_min_epi32(_mm256_max_epi32(vidx, vi_zero), vi_hm1);
            const __m256i vjy = _mm256_min_epi32(_mm256_max_epi32(_mm256_add_epi32(vidx, vi_one), vi_zero), vi_hm1);

            _mm256_store_si256(reinterpret_cast<__m256i*>(ix_buf), vix);
            _mm256_store_si256(reinterpret_cast<__m256i*>(jx_buf), vjx);
            _mm256_store_si256(reinterpret_cast<__m256i*>(iy_buf), viy);
            _mm256_store_si256(reinterpret_cast<__m256i*>(jy_buf), vjy);

            if (valid_mask == 0xFF) {
                for (int m = 0; m < 8; ++m) {
                    const uint16_t* br0 = bb + static_cast<int64_t>(iy_buf[m]) * b_sy;
                    const uint16_t* br1 = bb + static_cast<int64_t>(jy_buf[m]) * b_sy;
                    a0_buf[m] = static_cast<int32_t>(br0[ix_buf[m]]);
                    a1_buf[m] = static_cast<int32_t>(br0[jx_buf[m]]);
                    b0_buf[m] = static_cast<int32_t>(br1[ix_buf[m]]);
                    b1_buf[m] = static_cast<int32_t>(br1[jx_buf[m]]);
                }
                const __m256i vgx = _mm256_sub_epi32(vi_256, vfx);
                const __m256i vgy = _mm256_sub_epi32(vi_256, vfy);
                const __m256i top = _mm256_add_epi32(
                    _mm256_mullo_epi32(_mm256_load_si256(reinterpret_cast<const __m256i*>(a0_buf)), vgx),
                    _mm256_mullo_epi32(_mm256_load_si256(reinterpret_cast<const __m256i*>(a1_buf)), vfx));
                const __m256i bot = _mm256_add_epi32(
                    _mm256_mullo_epi32(_mm256_load_si256(reinterpret_cast<const __m256i*>(b0_buf)), vgx),
                    _mm256_mullo_epi32(_mm256_load_si256(reinterpret_cast<const __m256i*>(b1_buf)), vfx));
                const __m256i val = _mm256_srli_epi32(
                    _mm256_add_epi32(_mm256_mullo_epi32(top, vgy), _mm256_mullo_epi32(bot, vfy)), 16);
                const __m256i vref = _mm256_cvtepu16_epi32(
                    _mm_loadu_si128(reinterpret_cast<const __m128i*>(rrow + ix_i)));
                const __m256i diff = _mm256_sub_epi32(vref, val);

                v_sum_lo = _mm256_add_epi64(
                    v_sum_lo, _mm256_cvtepi32_epi64(_mm256_castsi256_si128(diff)));
                v_sum_hi = _mm256_add_epi64(
                    v_sum_hi, _mm256_cvtepi32_epi64(_mm256_extracti128_si256(diff, 1)));

                const __m256i diff_odd = _mm256_srli_epi64(diff, 32);
                v_sq_lo = _mm256_add_epi64(v_sq_lo, _mm256_mul_epi32(diff, diff));
                v_sq_hi = _mm256_add_epi64(v_sq_hi, _mm256_mul_epi32(diff_odd, diff_odd));
                acc_cnt += 8;
            } else {
                _mm256_store_si256(reinterpret_cast<__m256i*>(fx_buf), vfx);
                _mm256_store_si256(reinterpret_cast<__m256i*>(fy_buf), vfy);
                for (int m = 0; m < 8; ++m) {
                    if (!((valid_mask >> m) & 1)) {
                        continue;
                    }
                    const uint32_t fx = static_cast<uint32_t>(fx_buf[m]);
                    const uint32_t fy = static_cast<uint32_t>(fy_buf[m]);
                    const uint32_t gx = 256u - fx;
                    const uint32_t gy = 256u - fy;
                    const uint16_t* br0 = bb + static_cast<int64_t>(iy_buf[m]) * b_sy;
                    const uint16_t* br1 = bb + static_cast<int64_t>(jy_buf[m]) * b_sy;
                    const uint32_t top = static_cast<uint32_t>(br0[ix_buf[m]]) * gx
                                       + static_cast<uint32_t>(br0[jx_buf[m]]) * fx;
                    const uint32_t bot = static_cast<uint32_t>(br1[ix_buf[m]]) * gx
                                       + static_cast<uint32_t>(br1[jx_buf[m]]) * fx;
                    const uint32_t val = (top * gy + bot * fy) >> 16u;
                    const int64_t diff = static_cast<int64_t>(rrow[ix_i + m]) - static_cast<int64_t>(val);
                    scalar_sum += diff;
                    scalar_sq += diff * diff;
                    acc_cnt += 1;
                }
            }
        }

        for (; ix_i < nxx; ++ix_i) {
            const float dx_ = xs[ix_i] - cx_k;
            const float v = (v_dy - (dx_ * p08_k)) + ty_k;
            const float u = ((dx_ * p18_k) + u_dy) + tx_k;
            if (!(u >= 0.0f && u < wf && v >= 0.0f && v < hf)) {
                continue;
            }
            float uc = (u >= w_m1) ? u_clamp : u;
            if (uc < 0.0f) uc = 0.0f;
            const int32_t uidx = static_cast<int32_t>(uc);
            const uint32_t fx = static_cast<uint32_t>((uc - static_cast<float>(uidx)) * 256.0f);
            const int32_t ix = clamp_i32(uidx, len_x - 1);
            const int32_t jx = clamp_i32(uidx + 1, len_x - 1);

            float vc = (v >= h_m1) ? v_clamp : v;
            if (vc < 0.0f) vc = 0.0f;
            const int32_t vidx = static_cast<int32_t>(vc);
            const uint32_t fy = static_cast<uint32_t>((vc - static_cast<float>(vidx)) * 256.0f);
            const int32_t iy = clamp_i32(vidx, len_y - 1);
            const int32_t jy = clamp_i32(vidx + 1, len_y - 1);

            const uint32_t gx = 256u - fx;
            const uint32_t gy = 256u - fy;
            const uint16_t* br0 = bb + static_cast<int64_t>(iy) * b_sy;
            const uint16_t* br1 = bb + static_cast<int64_t>(jy) * b_sy;
            const uint32_t top = static_cast<uint32_t>(br0[ix]) * gx + static_cast<uint32_t>(br0[jx]) * fx;
            const uint32_t bot = static_cast<uint32_t>(br1[ix]) * gx + static_cast<uint32_t>(br1[jx]) * fx;
            const uint32_t val = (top * gy + bot * fy) >> 16u;
            const int64_t diff = static_cast<int64_t>(rrow[ix_i]) - static_cast<int64_t>(val);
            scalar_sum += diff;
            scalar_sq += diff * diff;
            acc_cnt += 1;
        }
    }

    alignas(32) int64_t red_sum[4], red_sq[4];
    _mm256_store_si256(reinterpret_cast<__m256i*>(red_sum), _mm256_add_epi64(v_sum_lo, v_sum_hi));
    _mm256_store_si256(reinterpret_cast<__m256i*>(red_sq), _mm256_add_epi64(v_sq_lo, v_sq_hi));
    out_sum = scalar_sum + red_sum[0] + red_sum[1] + red_sum[2] + red_sum[3];
    out_sq = scalar_sq + red_sq[0] + red_sq[1] + red_sq[2] + red_sq[3];
    out_cnt = acc_cnt;
}

struct FlatScoreGrid {
    std::vector<float> xs;
    std::vector<float> ys;
    std::vector<uint16_t> ref;
    int64_t count = 0;
    bool usable = false;
};

inline FlatScoreGrid make_flat_score_grid(
    const uint16_t* rb, int64_t ref_sy, const uint16_t* bb, int64_t b_sy, int64_t h, int64_t w,
    const float* xs, int64_t nxx, const float* ys, int64_t nyy
) {
    (void)bb;
    FlatScoreGrid grid;
    const int64_t count = nxx * nyy;
    const float u_clamp = static_cast<float>(static_cast<int32_t>(w)) - kAlignClampEdge;
    grid.usable = w >= 2 && h >= 1 && b_sy >= w && count >= 1 && count <= 131072
        && h * b_sy < (int64_t{1} << 30)
        && static_cast<int64_t>(u_clamp) <= w - 2;
    if (!grid.usable) {
        return grid;
    }
    const size_t padded = static_cast<size_t>((count + 7) & ~int64_t{7});
    grid.count = count;
    grid.xs.assign(padded, 0.0f);
    grid.ys.assign(padded, 0.0f);
    grid.ref.assign(padded, uint16_t{0});
    for (int64_t j = 0; j < nyy; ++j) {
        for (int64_t i = 0; i < nxx; ++i) {
            const size_t n = static_cast<size_t>(j * nxx + i);
            grid.xs[n] = xs[i];
            grid.ys[n] = ys[j];
            grid.ref[n] = rb[j * ref_sy + i];
        }
    }
    return grid;
}

inline int32_t load_u16_pair(const uint16_t* p) {
    int32_t v;
    std::memcpy(&v, p, sizeof(v));
    return v;
}

inline void score_block_flat_avx2(
    const FlatScoreGrid& grid,
    const uint16_t* bb, int64_t b_sy, int64_t h, int64_t w,
    float tx_k, float ty_k, float cx_k, float cy_k,
    float p08_k, float p0c_k, float p18_k, float p1c_k,
    int64_t& out_sum, int64_t& out_sq, int64_t& out_cnt
) {
    const int32_t len_x = static_cast<int32_t>(w);
    const int32_t len_y = static_cast<int32_t>(h);
    const float wf = static_cast<float>(len_x);
    const float hf = static_cast<float>(len_y);

    const __m256 v_cx = _mm256_set1_ps(cx_k);
    const __m256 v_cy = _mm256_set1_ps(cy_k);
    const __m256 v_p08 = _mm256_set1_ps(p08_k);
    const __m256 v_p0c = _mm256_set1_ps(p0c_k);
    const __m256 v_p18 = _mm256_set1_ps(p18_k);
    const __m256 v_p1c = _mm256_set1_ps(p1c_k);
    const __m256 v_tx = _mm256_set1_ps(tx_k);
    const __m256 v_ty = _mm256_set1_ps(ty_k);
    const __m256 v_zero = _mm256_setzero_ps();
    const __m256 v_wf = _mm256_set1_ps(wf);
    const __m256 v_hf = _mm256_set1_ps(hf);
    const __m256 v_wm1 = _mm256_set1_ps(static_cast<float>(len_x - 1));
    const __m256 v_hm1 = _mm256_set1_ps(static_cast<float>(len_y - 1));
    const __m256 v_uc = _mm256_set1_ps(wf - kAlignClampEdge);
    const __m256 v_vc = _mm256_set1_ps(hf - kAlignClampEdge);
    const __m256 v_256 = _mm256_set1_ps(256.0f);
    const __m256i vi_zero = _mm256_setzero_si256();
    const __m256i vi_one = _mm256_set1_epi32(1);
    const __m256i vi_256 = _mm256_set1_epi32(256);
    const __m256i vi_wm2 = _mm256_set1_epi32(len_x - 2);
    const __m256i vi_hm1 = _mm256_set1_epi32(len_y - 1);
    const __m256i vi_stride = _mm256_set1_epi32(static_cast<int32_t>(b_sy));
    const __m256i vi_bias = _mm256_set1_epi16(static_cast<int16_t>(0x8000));
    const __m256i vi_unbias = _mm256_set1_epi32(1 << 23);
    const __m256i lane_ids = _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7);

    __m256i v_sum = _mm256_setzero_si256();
    __m256i v_cnt = _mm256_setzero_si256();
    __m256i v_sq_even = _mm256_setzero_si256();
    __m256i v_sq_odd = _mm256_setzero_si256();
    alignas(32) int32_t off0[8], off1[8];

    const float* gx_ptr = grid.xs.data();
    const float* gy_ptr = grid.ys.data();
    const uint16_t* ref_ptr = grid.ref.data();
    const int64_t count = grid.count;

    for (int64_t n = 0; n < count; n += 8) {
        const __m256 dx_ = _mm256_sub_ps(_mm256_loadu_ps(gx_ptr + n), v_cx);
        const __m256 dy_ = _mm256_sub_ps(_mm256_loadu_ps(gy_ptr + n), v_cy);
        const __m256 v_dy = _mm256_mul_ps(dy_, v_p1c);
        const __m256 u_dy = _mm256_mul_ps(dy_, v_p0c);
        const __m256 v = _mm256_add_ps(_mm256_sub_ps(v_dy, _mm256_mul_ps(dx_, v_p08)), v_ty);
        const __m256 u = _mm256_add_ps(_mm256_add_ps(_mm256_mul_ps(dx_, v_p18), u_dy), v_tx);

        __m256 ok = _mm256_and_ps(
            _mm256_and_ps(_mm256_cmp_ps(u, v_zero, _CMP_GE_OQ), _mm256_cmp_ps(u, v_wf, _CMP_LT_OQ)),
            _mm256_and_ps(_mm256_cmp_ps(v, v_zero, _CMP_GE_OQ), _mm256_cmp_ps(v, v_hf, _CMP_LT_OQ)));
        if (n + 8 > count) {
            const __m256i real = _mm256_cmpgt_epi32(
                _mm256_set1_epi32(static_cast<int32_t>(count - n)), lane_ids);
            ok = _mm256_and_ps(ok, _mm256_castsi256_ps(real));
        }
        if (_mm256_movemask_ps(ok) == 0) {
            continue;
        }

        __m256 uc = _mm256_blendv_ps(u, v_uc, _mm256_cmp_ps(u, v_wm1, _CMP_GE_OQ));
        uc = _mm256_blendv_ps(uc, v_zero, _mm256_cmp_ps(uc, v_zero, _CMP_LT_OQ));
        const __m256i uidx = _mm256_cvttps_epi32(uc);
        const __m256i vfx = _mm256_cvttps_epi32(
            _mm256_mul_ps(_mm256_sub_ps(uc, _mm256_cvtepi32_ps(uidx)), v_256));
        const __m256i vix = _mm256_min_epi32(_mm256_max_epi32(uidx, vi_zero), vi_wm2);

        __m256 vc = _mm256_blendv_ps(v, v_vc, _mm256_cmp_ps(v, v_hm1, _CMP_GE_OQ));
        vc = _mm256_blendv_ps(vc, v_zero, _mm256_cmp_ps(vc, v_zero, _CMP_LT_OQ));
        const __m256i vidx = _mm256_cvttps_epi32(vc);
        const __m256i vfy = _mm256_cvttps_epi32(
            _mm256_mul_ps(_mm256_sub_ps(vc, _mm256_cvtepi32_ps(vidx)), v_256));
        const __m256i viy = _mm256_min_epi32(_mm256_max_epi32(vidx, vi_zero), vi_hm1);
        const __m256i vjy = _mm256_min_epi32(
            _mm256_max_epi32(_mm256_add_epi32(vidx, vi_one), vi_zero), vi_hm1);

        _mm256_store_si256(reinterpret_cast<__m256i*>(off0),
                           _mm256_add_epi32(_mm256_mullo_epi32(viy, vi_stride), vix));
        _mm256_store_si256(reinterpret_cast<__m256i*>(off1),
                           _mm256_add_epi32(_mm256_mullo_epi32(vjy, vi_stride), vix));
        const __m256i pair0 = _mm256_setr_epi32(
            load_u16_pair(bb + off0[0]), load_u16_pair(bb + off0[1]),
            load_u16_pair(bb + off0[2]), load_u16_pair(bb + off0[3]),
            load_u16_pair(bb + off0[4]), load_u16_pair(bb + off0[5]),
            load_u16_pair(bb + off0[6]), load_u16_pair(bb + off0[7]));
        const __m256i pair1 = _mm256_setr_epi32(
            load_u16_pair(bb + off1[0]), load_u16_pair(bb + off1[1]),
            load_u16_pair(bb + off1[2]), load_u16_pair(bb + off1[3]),
            load_u16_pair(bb + off1[4]), load_u16_pair(bb + off1[5]),
            load_u16_pair(bb + off1[6]), load_u16_pair(bb + off1[7]));

        const __m256i weights = _mm256_or_si256(_mm256_sub_epi32(vi_256, vfx), _mm256_slli_epi32(vfx, 16));
        const __m256i top = _mm256_add_epi32(
            _mm256_madd_epi16(_mm256_xor_si256(pair0, vi_bias), weights), vi_unbias);
        const __m256i bot = _mm256_add_epi32(
            _mm256_madd_epi16(_mm256_xor_si256(pair1, vi_bias), weights), vi_unbias);
        const __m256i val = _mm256_srli_epi32(
            _mm256_add_epi32(_mm256_slli_epi32(top, 8),
                             _mm256_mullo_epi32(_mm256_sub_epi32(bot, top), vfy)), 16);
        const __m256i vref = _mm256_cvtepu16_epi32(
            _mm_loadu_si128(reinterpret_cast<const __m128i*>(ref_ptr + n)));
        const __m256i oki = _mm256_castps_si256(ok);
        const __m256i diff = _mm256_and_si256(_mm256_sub_epi32(vref, val), oki);

        v_sum = _mm256_add_epi32(v_sum, diff);
        v_cnt = _mm256_sub_epi32(v_cnt, oki);
        const __m256i diff_odd = _mm256_srli_epi64(diff, 32);
        v_sq_even = _mm256_add_epi64(v_sq_even, _mm256_mul_epi32(diff, diff));
        v_sq_odd = _mm256_add_epi64(v_sq_odd, _mm256_mul_epi32(diff_odd, diff_odd));
    }

    alignas(32) int32_t red_sum[8], red_cnt[8];
    alignas(32) int64_t red_sq[4];
    _mm256_store_si256(reinterpret_cast<__m256i*>(red_sum), v_sum);
    _mm256_store_si256(reinterpret_cast<__m256i*>(red_cnt), v_cnt);
    _mm256_store_si256(reinterpret_cast<__m256i*>(red_sq), _mm256_add_epi64(v_sq_even, v_sq_odd));
    int64_t total = 0, samples = 0;
    for (int m = 0; m < 8; ++m) {
        total += red_sum[m];
        samples += red_cnt[m];
    }
    out_sum = total;
    out_sq = red_sq[0] + red_sq[1] + red_sq[2] + red_sq[3];
    out_cnt = samples;
}

inline void score_block_separable_avx2(
    const uint16_t* rb, int64_t ref_sy,
    const uint16_t* bb, int64_t b_sy, int64_t h, int64_t w,
    const float* xs, int64_t nxx, const float* ys, int64_t nyy,
    float tx_k, float ty_k, float cx_k, float cy_k,
    float p18_k, float p1c_k,
    int64_t& out_sum, int64_t& out_sq, int64_t& out_cnt
) {
    const int32_t len_x = static_cast<int32_t>(w);
    const int32_t len_y = static_cast<int32_t>(h);
    const float wf = static_cast<float>(len_x);
    const float hf = static_cast<float>(len_y);
    const float wm1 = static_cast<float>(len_x - 1);
    const float hm1 = static_cast<float>(len_y - 1);
    const float u_clamp = wf - kAlignClampEdge;
    const float v_clamp = hf - kAlignClampEdge;

    alignas(32) int32_t vx_ix[256];
    alignas(32) int32_t vx_w[256];
    alignas(32) int32_t vx_col[256];
    int64_t nvx = 0;
    for (int64_t i = 0; i < nxx; ++i) {
        const float u = ((xs[i] - cx_k) * p18_k) + tx_k;
        if (!(u >= 0.0f && u < wf)) {
            continue;
        }
        float uc = (u >= wm1) ? u_clamp : u;
        if (uc < 0.0f) uc = 0.0f;
        const int32_t uidx = static_cast<int32_t>(uc);
        const uint32_t fx = static_cast<uint32_t>((uc - static_cast<float>(uidx)) * 256.0f);
        const int32_t ix = uidx < 0 ? 0 : (uidx > len_x - 2 ? len_x - 2 : uidx);
        vx_ix[nvx] = ix;
        vx_w[nvx] = static_cast<int32_t>((256u - fx) | (fx << 16u));
        vx_col[nvx] = static_cast<int32_t>(i);
        ++nvx;
    }
    if (nvx == 0) {
        out_sum = out_sq = out_cnt = 0;
        return;
    }
    bool contiguous = true;
    const int32_t col0 = vx_col[0];
    for (int64_t m = 1; m < nvx; ++m) {
        if (vx_col[m] != col0 + m) {
            contiguous = false;
            break;
        }
    }

    const __m256i vi_bias = _mm256_set1_epi16(static_cast<int16_t>(0x8000));
    const __m256i vi_unbias = _mm256_set1_epi32(1 << 23);
    __m256i v_sum = _mm256_setzero_si256();
    __m256i v_sq_even = _mm256_setzero_si256();
    __m256i v_sq_odd = _mm256_setzero_si256();
    int64_t tail_sum = 0, tail_sq = 0, valid_rows = 0;

    for (int64_t j = 0; j < nyy; ++j) {
        const float v = ((ys[j] - cy_k) * p1c_k) + ty_k;
        if (!(v >= 0.0f && v < hf)) {
            continue;
        }
        ++valid_rows;
        float vc = (v >= hm1) ? v_clamp : v;
        if (vc < 0.0f) vc = 0.0f;
        const int32_t vidx = static_cast<int32_t>(vc);
        const uint32_t fy = static_cast<uint32_t>((vc - static_cast<float>(vidx)) * 256.0f);
        const int32_t iy = vidx < 0 ? 0 : (vidx > len_y - 1 ? len_y - 1 : vidx);
        const int32_t jy = (vidx + 1) < 0 ? 0 : ((vidx + 1) > len_y - 1 ? len_y - 1 : (vidx + 1));
        const uint16_t* br0 = bb + static_cast<int64_t>(iy) * b_sy;
        const uint16_t* br1 = bb + static_cast<int64_t>(jy) * b_sy;
        const uint16_t* rrow = rb + j * ref_sy;
        const __m256i v_fy = _mm256_set1_epi32(static_cast<int32_t>(fy));

        int64_t m = 0;
        for (; m + 8 <= nvx; m += 8) {
            const __m256i pair0 = _mm256_setr_epi32(
                load_u16_pair(br0 + vx_ix[m + 0]), load_u16_pair(br0 + vx_ix[m + 1]),
                load_u16_pair(br0 + vx_ix[m + 2]), load_u16_pair(br0 + vx_ix[m + 3]),
                load_u16_pair(br0 + vx_ix[m + 4]), load_u16_pair(br0 + vx_ix[m + 5]),
                load_u16_pair(br0 + vx_ix[m + 6]), load_u16_pair(br0 + vx_ix[m + 7]));
            const __m256i pair1 = _mm256_setr_epi32(
                load_u16_pair(br1 + vx_ix[m + 0]), load_u16_pair(br1 + vx_ix[m + 1]),
                load_u16_pair(br1 + vx_ix[m + 2]), load_u16_pair(br1 + vx_ix[m + 3]),
                load_u16_pair(br1 + vx_ix[m + 4]), load_u16_pair(br1 + vx_ix[m + 5]),
                load_u16_pair(br1 + vx_ix[m + 6]), load_u16_pair(br1 + vx_ix[m + 7]));
            const __m256i weights = _mm256_load_si256(reinterpret_cast<const __m256i*>(vx_w + m));
            const __m256i top = _mm256_add_epi32(
                _mm256_madd_epi16(_mm256_xor_si256(pair0, vi_bias), weights), vi_unbias);
            const __m256i bot = _mm256_add_epi32(
                _mm256_madd_epi16(_mm256_xor_si256(pair1, vi_bias), weights), vi_unbias);
            const __m256i val = _mm256_srli_epi32(
                _mm256_add_epi32(_mm256_slli_epi32(top, 8),
                                 _mm256_mullo_epi32(_mm256_sub_epi32(bot, top), v_fy)), 16);
            const __m256i vref = contiguous
                ? _mm256_cvtepu16_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(rrow + col0 + m)))
                : _mm256_setr_epi32(
                    static_cast<int32_t>(rrow[vx_col[m + 0]]), static_cast<int32_t>(rrow[vx_col[m + 1]]),
                    static_cast<int32_t>(rrow[vx_col[m + 2]]), static_cast<int32_t>(rrow[vx_col[m + 3]]),
                    static_cast<int32_t>(rrow[vx_col[m + 4]]), static_cast<int32_t>(rrow[vx_col[m + 5]]),
                    static_cast<int32_t>(rrow[vx_col[m + 6]]), static_cast<int32_t>(rrow[vx_col[m + 7]]));
            const __m256i diff = _mm256_sub_epi32(vref, val);
            v_sum = _mm256_add_epi32(v_sum, diff);
            const __m256i diff_odd = _mm256_srli_epi64(diff, 32);
            v_sq_even = _mm256_add_epi64(v_sq_even, _mm256_mul_epi32(diff, diff));
            v_sq_odd = _mm256_add_epi64(v_sq_odd, _mm256_mul_epi32(diff_odd, diff_odd));
        }
        const uint32_t gy = 256u - fy;
        for (; m < nvx; ++m) {
            const int32_t ix = vx_ix[m];
            const uint32_t wv = static_cast<uint32_t>(vx_w[m]);
            const uint32_t gx = wv & 0xffffu;
            const uint32_t fx = wv >> 16u;
            const uint32_t top = static_cast<uint32_t>(br0[ix]) * gx + static_cast<uint32_t>(br0[ix + 1]) * fx;
            const uint32_t bot = static_cast<uint32_t>(br1[ix]) * gx + static_cast<uint32_t>(br1[ix + 1]) * fx;
            const uint32_t val = (top * gy + bot * fy) >> 16u;
            const int64_t diff = static_cast<int64_t>(rrow[vx_col[m]]) - static_cast<int64_t>(val);
            tail_sum += diff;
            tail_sq += diff * diff;
        }
    }

    alignas(32) int32_t red_sum[8];
    alignas(32) int64_t red_sq[4];
    _mm256_store_si256(reinterpret_cast<__m256i*>(red_sum), v_sum);
    _mm256_store_si256(reinterpret_cast<__m256i*>(red_sq), _mm256_add_epi64(v_sq_even, v_sq_odd));
    int64_t total = tail_sum;
    for (int i = 0; i < 8; ++i) {
        total += red_sum[i];
    }
    out_sum = total;
    out_sq = tail_sq + red_sq[0] + red_sq[1] + red_sq[2] + red_sq[3];
    out_cnt = valid_rows * nvx;
}

}

void align_score_chunk_packed_avx2(
    const uint16_t* rb, int64_t ref_sy,
    const uint16_t* bb, int64_t b_sy, int64_t h, int64_t w,
    const float* xs, int64_t nxx, const float* ys, int64_t nyy,
    const float* p08, const float* p0c, const float* p18, const float* p1c,
    const float* tx, const float* ty, const float* cx, const float* cy,
    const int64_t* idx, int64_t k_start, int64_t k_stop,
    int64_t* ssum, int64_t* ssq, int64_t* cnt
) {
    const FlatScoreGrid grid = make_flat_score_grid(rb, ref_sy, bb, b_sy, h, w, xs, nxx, ys, nyy);
    bool use_flat = grid.usable;
    const uint16_t* const ref_low = ref_sy < 0 ? rb + (nyy - 1) * ref_sy : rb;
    const uint64_t ref_bytes =
        static_cast<uint64_t>((nyy - 1) * (ref_sy < 0 ? -ref_sy : ref_sy) + nxx) * sizeof(uint16_t);
    const uint64_t xs_bytes = static_cast<uint64_t>(nxx) * sizeof(float);
    const uint64_t ys_bytes = static_cast<uint64_t>(nyy) * sizeof(float);
    const auto slot_touches = [](const int64_t* slot, const void* low, uint64_t bytes) {
        const auto a = reinterpret_cast<uintptr_t>(slot);
        const auto b = reinterpret_cast<uintptr_t>(low);
        return bytes != 0 && (a <= b ? b - a < sizeof(int64_t) : a - b < bytes);
    };
    for (int64_t k = k_start; k < k_stop; ++k) {
        const int64_t ci = idx[k];
        int64_t acc_sum = 0, acc_sq = 0, acc_cnt = 0;
        if (use_flat) {
            score_block_flat_avx2(
                grid, bb, b_sy, h, w,
                tx[ci], ty[ci], cx[ci], cy[ci],
                p08[ci], p0c[ci], p18[ci], p1c[ci],
                acc_sum, acc_sq, acc_cnt);
        } else {
            score_block_packed_avx2(
                rb, ref_sy, bb, b_sy, h, w, xs, nxx, ys, nyy,
                tx[ci], ty[ci], cx[ci], cy[ci],
                p08[ci], p0c[ci], p18[ci], p1c[ci],
                acc_sum, acc_sq, acc_cnt);
        }
        ssum[ci] = acc_sum;
        ssq[ci] = acc_sq;
        cnt[ci] = acc_cnt;
        if (use_flat) {
            for (const int64_t* slot : {ssum + ci, ssq + ci, cnt + ci}) {
                if (slot_touches(slot, xs, xs_bytes) || slot_touches(slot, ys, ys_bytes)
                        || slot_touches(slot, ref_low, ref_bytes)) {
                    use_flat = false;
                }
            }
        }
    }
}

void align_score_grid_4d_packed_avx2(
    const uint16_t* rb, int64_t ref_sy,
    const uint16_t* bb, int64_t b_sy, int64_t h, int64_t w,
    const float* xs, int64_t nxx, const float* ys, int64_t nyy,
    float tx0, float ty0,
    const float* cx_tab, const float* cy_tab,
    const float* p08b, int64_t p08_sy, int64_t p08_sx,
    const float* p18b, int64_t p18_sy, int64_t p18_sx,
    int64_t n0, int64_t n1, int64_t n2, int64_t n3,
    int64_t k_start, int64_t k_stop,
    int64_t* out_best_k, float* out_best_sc, int64_t slot
) {
    (void)n3;
    const float hf = static_cast<float>(h);
    const float wf = static_cast<float>(w);
    const float x_lo = xs[0], x_hi = xs[nxx - 1];
    const float y_lo = ys[0], y_hi = ys[nyy - 1];
    float best_sc = std::numeric_limits<float>::infinity();
    int64_t best_k = -1;
    const FlatScoreGrid grid = make_flat_score_grid(rb, ref_sy, bb, b_sy, h, w, xs, nxx, ys, nyy);

    for (int64_t k = k_start; k < k_stop; ++k) {
        int64_t rem = k;
        const int64_t t0 = rem % n0;
        rem /= n0;
        const int64_t t1 = rem % n1;
        rem /= n1;
        const int64_t t2 = rem % n2;
        const int64_t t3 = rem / n2;

        const float cx_k = cx_tab[t0];
        const float cy_k = cy_tab[t1];
        const float p08_k = p08b[t3 * p08_sy + t2 * p08_sx];
        const float p18_k = p18b[t3 * p18_sy + t2 * p18_sx];
        const float p0c_k = p08_k;
        const float p1c_k = p18_k;

        if (!alignment_grid_overlaps(x_lo, x_hi, y_lo, y_hi, cx_k, cy_k, tx0, ty0,
                                     p08_k, p18_k, wf, hf)) {
            continue;
        }

        int64_t acc_sum = 0, acc_sq = 0, acc_cnt = 0;
        if (grid.usable && p08_k == 0.0f && p0c_k == 0.0f && nxx <= 256) {
            score_block_separable_avx2(
                rb, ref_sy, bb, b_sy, h, w, xs, nxx, ys, nyy,
                tx0, ty0, cx_k, cy_k, p18_k, p1c_k,
                acc_sum, acc_sq, acc_cnt);
        } else if (grid.usable) {
            score_block_flat_avx2(
                grid, bb, b_sy, h, w,
                tx0, ty0, cx_k, cy_k,
                p08_k, p0c_k, p18_k, p1c_k,
                acc_sum, acc_sq, acc_cnt);
        } else {
            score_block_packed_avx2(
                rb, ref_sy, bb, b_sy, h, w, xs, nxx, ys, nyy,
                tx0, ty0, cx_k, cy_k,
                p08_k, p0c_k, p18_k, p1c_k,
                acc_sum, acc_sq, acc_cnt);
        }
        if (acc_cnt >= 2) {
            const double denom = static_cast<double>(static_cast<float>(acc_cnt));
            const float msq_f = static_cast<float>(static_cast<double>(acc_sq) / denom);
            const float msu_f = static_cast<float>(static_cast<double>(acc_sum) / denom);
            const float var_f = msq_f - (msu_f * msu_f);
            if (var_f >= 0.0f) {
                const float sc = std::sqrt(var_f);
                if (sc < best_sc) {
                    best_sc = sc;
                    best_k = k;
                }
            }
        }
    }
    out_best_k[slot] = best_k;
    out_best_sc[slot] = best_sc;
}

void align_score_grid_4d_parallel_avx2(
    const uint16_t* rb, int64_t ref_sy,
    const uint16_t* bb, int64_t b_sy, int64_t h, int64_t w,
    const float* xs, int64_t nxx, const float* ys, int64_t nyy,
    float tx0, float ty0,
    const float* cx_tab, const float* cy_tab,
    const float* p08b, int64_t p08_sy, int64_t p08_sx,
    const float* p18b, int64_t p18_sy, int64_t p18_sx,
    int64_t n0, int64_t n1, int64_t n2, int64_t n3,
    int64_t k_start, int64_t k_stop, int num_threads,
    int64_t* out_best_k, float* out_best_sc
) {
    (void)n3;
    const int64_t total = k_stop - k_start;
    if (total <= 0) {
        *out_best_k = -1;
        *out_best_sc = std::numeric_limits<float>::infinity();
        return;
    }
    const float hf = static_cast<float>(h);
    const float wf = static_cast<float>(w);
    const float x_lo = xs[0], x_hi = xs[nxx - 1];
    const float y_lo = ys[0], y_hi = ys[nyy - 1];
    const FlatScoreGrid grid = make_flat_score_grid(rb, ref_sy, bb, b_sy, h, w, xs, nxx, ys, nyy);
    const int max_workers = clamp_threads(num_threads, std::max<int64_t>(1, total / 16));
    const int64_t band = std::max<int64_t>(16, total / std::max<int64_t>(1, static_cast<int64_t>(max_workers) * 4));
    std::vector<int64_t> slot_k(static_cast<size_t>(max_workers), -1);
    std::vector<float> slot_sc(static_cast<size_t>(max_workers), std::numeric_limits<float>::infinity());

    parallel_bands_indexed(total, band, max_workers, [&](int slot, int64_t b0, int64_t b1) {
        float best_sc = slot_sc[static_cast<size_t>(slot)];
        int64_t best_k = slot_k[static_cast<size_t>(slot)];
        for (int64_t k = k_start + b0; k < k_start + b1; ++k) {
            int64_t rem = k;
            const int64_t t0 = rem % n0;
            rem /= n0;
            const int64_t t1 = rem % n1;
            rem /= n1;
            const int64_t t2 = rem % n2;
            const int64_t t3 = rem / n2;

            const float cx_k = cx_tab[t0];
            const float cy_k = cy_tab[t1];
            const float p08_k = p08b[t3 * p08_sy + t2 * p08_sx];
            const float p18_k = p18b[t3 * p18_sy + t2 * p18_sx];
            if (!alignment_grid_overlaps(x_lo, x_hi, y_lo, y_hi, cx_k, cy_k, tx0, ty0,
                                         p08_k, p18_k, wf, hf)) {
                continue;
            }
            int64_t acc_sum = 0, acc_sq = 0, acc_cnt = 0;
            if (grid.usable && p08_k == 0.0f && nxx <= 256) {
                score_block_separable_avx2(
                    rb, ref_sy, bb, b_sy, h, w, xs, nxx, ys, nyy,
                    tx0, ty0, cx_k, cy_k, p18_k, p18_k,
                    acc_sum, acc_sq, acc_cnt);
            } else if (grid.usable) {
                score_block_flat_avx2(
                    grid, bb, b_sy, h, w,
                    tx0, ty0, cx_k, cy_k,
                    p08_k, p08_k, p18_k, p18_k,
                    acc_sum, acc_sq, acc_cnt);
            } else {
                score_block_packed_avx2(
                    rb, ref_sy, bb, b_sy, h, w, xs, nxx, ys, nyy,
                    tx0, ty0, cx_k, cy_k,
                    p08_k, p08_k, p18_k, p18_k,
                    acc_sum, acc_sq, acc_cnt);
            }
            if (acc_cnt >= 2) {
                const double denom = static_cast<double>(static_cast<float>(acc_cnt));
                const float msq_f = static_cast<float>(static_cast<double>(acc_sq) / denom);
                const float msu_f = static_cast<float>(static_cast<double>(acc_sum) / denom);
                const float var_f = msq_f - (msu_f * msu_f);
                if (var_f >= 0.0f) {
                    const float sc = std::sqrt(var_f);
                    if (sc < best_sc || (sc == best_sc && (best_k < 0 || k < best_k))) {
                        best_sc = sc;
                        best_k = k;
                    }
                }
            }
        }
        slot_k[static_cast<size_t>(slot)] = best_k;
        slot_sc[static_cast<size_t>(slot)] = best_sc;
    });

    float best_sc = std::numeric_limits<float>::infinity();
    int64_t best_k = -1;
    for (int s = 0; s < max_workers; ++s) {
        const int64_t sk = slot_k[static_cast<size_t>(s)];
        const float sc = slot_sc[static_cast<size_t>(s)];
        if (sk >= 0 && (sc < best_sc || (sc == best_sc && (best_k < 0 || sk < best_k)))) {
            best_sc = sc;
            best_k = sk;
        }
    }
    *out_best_k = best_k;
    *out_best_sc = best_sc;
}

#else

void align_valid_mask_row_avx2(uint8_t*, int64_t, float, float, float, float, float, float, float, float, float) {}
void align_gray16_rgb_row_avx2(const void*, bool, uint16_t*, int64_t, int64_t) {}
void align_down_half_vert_row_avx2(const uint16_t*, const uint16_t*, const uint16_t*, const uint16_t*, uint32_t*, int64_t) {}
void align_down_half_horiz_row_avx2(const uint32_t*, uint16_t*, int64_t, int64_t) {}
void align_fast_downsize_u16_row_avx2(const uint16_t*, const uint16_t*, uint16_t*, int64_t, int64_t) {}
void align_warp_translation_rgb_row_avx2(const void*, const void*, bool, void*, int64_t, const int32_t*, const int32_t*, const uint32_t*, const uint8_t*, uint32_t, bool, int64_t) {}
void align_warp_translation_gray_row_avx2(const void*, const void*, bool, void*, int64_t, const int32_t*, const int32_t*, const uint32_t*, const uint8_t*, uint32_t) {}
void align_refine_dense_row_avx2(const uint16_t*, const uint16_t*, const uint16_t*, const int32_t*, int64_t, uint32_t, int64_t*, int64_t*) {}
void align_warp_alignment_row_avx2(const void*, int64_t, int64_t, bool, void*, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, bool, float, float, float, float, float, float, float) {}
void align_score_chunk_packed_avx2(const uint16_t*, int64_t, const uint16_t*, int64_t, int64_t, int64_t, const float*, int64_t, const float*, int64_t, const float*, const float*, const float*, const float*, const float*, const float*, const float*, const float*, const int64_t*, int64_t, int64_t, int64_t*, int64_t*, int64_t*) {}
void align_score_grid_4d_packed_avx2(const uint16_t*, int64_t, const uint16_t*, int64_t, int64_t, int64_t, const float*, int64_t, const float*, int64_t, float, float, const float*, const float*, const float*, int64_t, int64_t, const float*, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t*, float*, int64_t) {}
void align_score_grid_4d_parallel_avx2(const uint16_t*, int64_t, const uint16_t*, int64_t, int64_t, int64_t, const float*, int64_t, const float*, int64_t, float, float, const float*, const float*, const float*, int64_t, int64_t, const float*, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int, int64_t*, float*) {}

#endif

}  // namespace simd
}  // namespace openfocus
