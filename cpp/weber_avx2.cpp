#include "weber_avx2.hpp"

#if defined(__AVX2__)

#include <immintrin.h>

#include <algorithm>
#include <type_traits>

// AVX2 row kernels for OpenFocus A Weber fusion. Compiled with -mavx2 and
// floating-point contraction disabled (-ffp-contract=off / /fp:strict), so
// every product, sum, division, and rounding operation matches the scalar
// reference bit for bit.

namespace openfocus::weber {
namespace {

constexpr float kThird = static_cast<float>(1.0 / 3.0);
constexpr float kScoreFloor = static_cast<float>(1e-6);
constexpr float kWeightFloor = static_cast<float>(1e-12);

inline __m256 load8_as_f32(const uint8_t* p) {
    const __m128i bytes = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(p));
    return _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(bytes));
}

inline __m256 load8_as_f32(const uint16_t* p) {
    const __m128i words = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p));
    return _mm256_cvtepi32_ps(_mm256_cvtepu16_epi32(words));
}

inline __m256 load8_as_f32(const float* p) {
    return _mm256_loadu_ps(p);
}

inline void deinterleave_rgb8_f32(const uint8_t* p, __m256& vr, __m256& vg, __m256& vb) {
    const __m256i src = _mm256_inserti128_si256(
        _mm256_castsi128_si256(_mm_loadu_si128(reinterpret_cast<const __m128i*>(p))),
        _mm_loadu_si128(reinterpret_cast<const __m128i*>(p + 8)), 1);
    const __m256i r = _mm256_shuffle_epi8(src, _mm256_setr_epi8(
        0, -1, -1, -1, 3, -1, -1, -1, 6, -1, -1, -1, 9, -1, -1, -1,
        4, -1, -1, -1, 7, -1, -1, -1, 10, -1, -1, -1, 13, -1, -1, -1));
    const __m256i g = _mm256_shuffle_epi8(src, _mm256_setr_epi8(
        1, -1, -1, -1, 4, -1, -1, -1, 7, -1, -1, -1, 10, -1, -1, -1,
        5, -1, -1, -1, 8, -1, -1, -1, 11, -1, -1, -1, 14, -1, -1, -1));
    const __m256i b = _mm256_shuffle_epi8(src, _mm256_setr_epi8(
        2, -1, -1, -1, 5, -1, -1, -1, 8, -1, -1, -1, 11, -1, -1, -1,
        6, -1, -1, -1, 9, -1, -1, -1, 12, -1, -1, -1, 15, -1, -1, -1));
    vr = _mm256_cvtepi32_ps(r);
    vg = _mm256_cvtepi32_ps(g);
    vb = _mm256_cvtepi32_ps(b);
}

inline void deinterleave_rgb8_f32(const uint16_t* p, __m256& vr, __m256& vg, __m256& vb) {
    const __m256i lo = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p));
    const __m256i hi = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p + 8));
    const __m256i r = _mm256_or_si256(
        _mm256_shuffle_epi8(lo, _mm256_setr_epi8(
            0, 1, -1, -1, 6, 7, -1, -1, 12, 13, -1, -1, -1, -1, -1, -1,
            8, 9, -1, -1, 14, 15, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1)),
        _mm256_shuffle_epi8(hi, _mm256_setr_epi8(
            -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, 2, 3, -1, -1,
            -1, -1, -1, -1, -1, -1, -1, -1, 4, 5, -1, -1, 10, 11, -1, -1)));
    const __m256i g = _mm256_or_si256(
        _mm256_shuffle_epi8(lo, _mm256_setr_epi8(
            2, 3, -1, -1, 8, 9, -1, -1, 14, 15, -1, -1, -1, -1, -1, -1,
            10, 11, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1)),
        _mm256_shuffle_epi8(hi, _mm256_setr_epi8(
            -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, 4, 5, -1, -1,
            -1, -1, -1, -1, 0, 1, -1, -1, 6, 7, -1, -1, 12, 13, -1, -1)));
    const __m256i b = _mm256_or_si256(
        _mm256_shuffle_epi8(lo, _mm256_setr_epi8(
            4, 5, -1, -1, 10, 11, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1,
            12, 13, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1)),
        _mm256_shuffle_epi8(hi, _mm256_setr_epi8(
            -1, -1, -1, -1, -1, -1, -1, -1, 0, 1, -1, -1, 6, 7, -1, -1,
            -1, -1, -1, -1, 2, 3, -1, -1, 8, 9, -1, -1, 14, 15, -1, -1)));
    vr = _mm256_cvtepi32_ps(r);
    vg = _mm256_cvtepi32_ps(g);
    vb = _mm256_cvtepi32_ps(b);
}

inline void deinterleave_rgb8_f32(const float* p, __m256& vr, __m256& vg, __m256& vb) {
    const __m256 v0 = _mm256_loadu_ps(p);
    const __m256 v1 = _mm256_loadu_ps(p + 8);
    const __m256 v2 = _mm256_loadu_ps(p + 16);

    const __m256 r0 = _mm256_permutevar8x32_ps(v0, _mm256_setr_epi32(0, 3, 6, 0, 0, 0, 0, 0));
    const __m256 r1 = _mm256_permutevar8x32_ps(v1, _mm256_setr_epi32(0, 0, 0, 1, 4, 7, 0, 0));
    const __m256 r2 = _mm256_permutevar8x32_ps(v2, _mm256_setr_epi32(0, 0, 0, 0, 0, 0, 2, 5));
    vr = _mm256_blend_ps(_mm256_blend_ps(r0, r1, 0x38), r2, 0xC0);

    const __m256 g0 = _mm256_permutevar8x32_ps(v0, _mm256_setr_epi32(1, 4, 7, 0, 0, 0, 0, 0));
    const __m256 g1 = _mm256_permutevar8x32_ps(v1, _mm256_setr_epi32(0, 0, 0, 2, 5, 0, 0, 0));
    const __m256 g2 = _mm256_permutevar8x32_ps(v2, _mm256_setr_epi32(0, 0, 0, 0, 0, 0, 3, 6));
    vg = _mm256_blend_ps(_mm256_blend_ps(g0, g1, 0x18), g2, 0xE0);

    const __m256 b0 = _mm256_permutevar8x32_ps(v0, _mm256_setr_epi32(2, 5, 0, 0, 0, 0, 0, 0));
    const __m256 b1 = _mm256_permutevar8x32_ps(v1, _mm256_setr_epi32(0, 0, 0, 3, 6, 0, 0, 0));
    const __m256 b2 = _mm256_permutevar8x32_ps(v2, _mm256_setr_epi32(0, 0, 0, 0, 0, 1, 4, 7));
    vb = _mm256_blend_ps(_mm256_blend_ps(b0, b1, 0x1C), b2, 0xE0);
}

template <typename T>
int64_t gray_row_impl(const T* row, int64_t width, int64_t channels, float scale, float* out) {
    if (channels != 1 && channels != 3) {
        return 0;
    }
    const __m256 v_scale = _mm256_set1_ps(scale);
    int64_t x = 0;
    if (channels == 3) {
        const __m256 v_third = _mm256_set1_ps(kThird);
        for (; x + 8 <= width; x += 8) {
            __m256 vr, vg, vb;
            deinterleave_rgb8_f32(row + x * 3, vr, vg, vb);
            const __m256 r = _mm256_mul_ps(vr, v_scale);
            const __m256 g = _mm256_mul_ps(vg, v_scale);
            const __m256 b = _mm256_mul_ps(vb, v_scale);
            const __m256 sum = _mm256_add_ps(_mm256_add_ps(r, g), b);
            _mm256_storeu_ps(out + x, _mm256_mul_ps(sum, v_third));
        }
    } else {
        for (; x + 8 <= width; x += 8) {
            _mm256_storeu_ps(out + x, _mm256_mul_ps(load8_as_f32(row + x), v_scale));
        }
    }
    return x;
}

template <typename T>
int64_t fuse_row_impl(const T* src, int64_t width, int64_t channels, float scale,
                      const float* score, float* max_score, float* weight_sum,
                      float* accum, bool first) {
    if (channels != 1 && channels != 3) {
        return 0;
    }
    const __m256 v_floor = _mm256_set1_ps(kScoreFloor);
    const __m256 v_one = _mm256_set1_ps(1.0f);
    const __m256 v_scale = _mm256_set1_ps(scale);
    int64_t x = 0;

    if (first) {
        if (channels == 1) {
            for (; x + 8 <= width; x += 8) {
                const __m256 sc = _mm256_max_ps(_mm256_loadu_ps(score + x), v_floor);
                _mm256_storeu_ps(max_score + x, sc);
                _mm256_storeu_ps(weight_sum + x, v_one);
                _mm256_storeu_ps(accum + x, _mm256_mul_ps(load8_as_f32(src + x), v_scale));
            }
        } else {
            for (; x + 8 <= width; x += 8) {
                const __m256 sc = _mm256_max_ps(_mm256_loadu_ps(score + x), v_floor);
                _mm256_storeu_ps(max_score + x, sc);
                _mm256_storeu_ps(weight_sum + x, v_one);
                const int64_t off = x * 3;
                _mm256_storeu_ps(accum + off, _mm256_mul_ps(load8_as_f32(src + off), v_scale));
                _mm256_storeu_ps(accum + off + 8, _mm256_mul_ps(load8_as_f32(src + off + 8), v_scale));
                _mm256_storeu_ps(accum + off + 16, _mm256_mul_ps(load8_as_f32(src + off + 16), v_scale));
            }
        }
        return x;
    }

    if (channels == 1) {
        for (; x + 8 <= width; x += 8) {
            const __m256 sc = _mm256_max_ps(_mm256_loadu_ps(score + x), v_floor);
            const __m256 cur = _mm256_loadu_ps(max_score + x);
            const __m256 gt = _mm256_cmp_ps(sc, cur, _CMP_GT_OQ);
            const __m256 num = _mm256_blendv_ps(sc, cur, gt);
            const __m256 den = _mm256_blendv_ps(cur, sc, gt);
            const __m256 r_raw = _mm256_div_ps(num, den);
            const __m256 r = _mm256_blendv_ps(r_raw, _mm256_min_ps(r_raw, v_one), gt);
            const __m256 r2 = _mm256_mul_ps(r, r);
            const __m256 r4 = _mm256_mul_ps(r2, r2);
            const __m256 r8 = _mm256_mul_ps(r4, r4);
            const __m256 pow16 = _mm256_mul_ps(r8, r8);

            const __m256 mul_acc = _mm256_blendv_ps(v_one, pow16, gt);
            const __m256 mul_src = _mm256_blendv_ps(pow16, v_one, gt);

            _mm256_storeu_ps(max_score + x, _mm256_blendv_ps(cur, sc, gt));
            const __m256 wsum = _mm256_loadu_ps(weight_sum + x);
            _mm256_storeu_ps(weight_sum + x, _mm256_add_ps(_mm256_mul_ps(wsum, mul_acc), mul_src));

            const __m256 s = _mm256_mul_ps(load8_as_f32(src + x), v_scale);
            const __m256 acc = _mm256_loadu_ps(accum + x);
            _mm256_storeu_ps(accum + x,
                             _mm256_add_ps(_mm256_mul_ps(acc, mul_acc), _mm256_mul_ps(s, mul_src)));
        }
    } else {
        const __m256i idx0 = _mm256_setr_epi32(0, 0, 0, 1, 1, 1, 2, 2);
        const __m256i idx1 = _mm256_setr_epi32(2, 3, 3, 3, 4, 4, 4, 5);
        const __m256i idx2 = _mm256_setr_epi32(5, 5, 6, 6, 6, 7, 7, 7);
        for (; x + 8 <= width; x += 8) {
            const __m256 sc = _mm256_max_ps(_mm256_loadu_ps(score + x), v_floor);
            const __m256 cur = _mm256_loadu_ps(max_score + x);
            const __m256 gt = _mm256_cmp_ps(sc, cur, _CMP_GT_OQ);
            const __m256 num = _mm256_blendv_ps(sc, cur, gt);
            const __m256 den = _mm256_blendv_ps(cur, sc, gt);
            const __m256 r_raw = _mm256_div_ps(num, den);
            const __m256 r = _mm256_blendv_ps(r_raw, _mm256_min_ps(r_raw, v_one), gt);
            const __m256 r2 = _mm256_mul_ps(r, r);
            const __m256 r4 = _mm256_mul_ps(r2, r2);
            const __m256 r8 = _mm256_mul_ps(r4, r4);
            const __m256 pow16 = _mm256_mul_ps(r8, r8);

            const __m256 mul_acc = _mm256_blendv_ps(v_one, pow16, gt);
            const __m256 mul_src = _mm256_blendv_ps(pow16, v_one, gt);

            _mm256_storeu_ps(max_score + x, _mm256_blendv_ps(cur, sc, gt));
            const __m256 wsum = _mm256_loadu_ps(weight_sum + x);
            _mm256_storeu_ps(weight_sum + x, _mm256_add_ps(_mm256_mul_ps(wsum, mul_acc), mul_src));

            const __m256 ma0 = _mm256_permutevar8x32_ps(mul_acc, idx0);
            const __m256 ma1 = _mm256_permutevar8x32_ps(mul_acc, idx1);
            const __m256 ma2 = _mm256_permutevar8x32_ps(mul_acc, idx2);
            const __m256 ms0 = _mm256_permutevar8x32_ps(mul_src, idx0);
            const __m256 ms1 = _mm256_permutevar8x32_ps(mul_src, idx1);
            const __m256 ms2 = _mm256_permutevar8x32_ps(mul_src, idx2);

            const int64_t off = x * 3;
            const __m256 s0 = _mm256_mul_ps(load8_as_f32(src + off), v_scale);
            const __m256 a0 = _mm256_loadu_ps(accum + off);
            _mm256_storeu_ps(accum + off,
                             _mm256_add_ps(_mm256_mul_ps(a0, ma0), _mm256_mul_ps(s0, ms0)));

            const __m256 s1 = _mm256_mul_ps(load8_as_f32(src + off + 8), v_scale);
            const __m256 a1 = _mm256_loadu_ps(accum + off + 8);
            _mm256_storeu_ps(accum + off + 8,
                             _mm256_add_ps(_mm256_mul_ps(a1, ma1), _mm256_mul_ps(s1, ms1)));

            const __m256 s2 = _mm256_mul_ps(load8_as_f32(src + off + 16), v_scale);
            const __m256 a2 = _mm256_loadu_ps(accum + off + 16);
            _mm256_storeu_ps(accum + off + 16,
                             _mm256_add_ps(_mm256_mul_ps(a2, ma2), _mm256_mul_ps(s2, ms2)));
        }
    }
    return x;
}

inline void store8_u8_rounded_clamped(uint8_t* dst, __m256 val, __m256 v_zero, __m256 v_255) {
    const __m256 rounded = _mm256_round_ps(val, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    const __m256 clamped = _mm256_min_ps(_mm256_max_ps(rounded, v_zero), v_255);
    const __m256i qi = _mm256_cvttps_epi32(clamped);
    const __m256i p16 = _mm256_permute4x64_epi64(_mm256_packs_epi32(qi, qi), 0xD8);
    const __m128i p8 = _mm_packus_epi16(_mm256_castsi256_si128(p16), _mm256_castsi256_si128(p16));
    _mm_storel_epi64(reinterpret_cast<__m128i*>(dst), p8);
}

template <typename T>
int64_t finalize_row_impl(const float* accum, const float* weight_sum, T* out,
                          int64_t width, int64_t channels) {
    if (channels != 1 && channels != 3) {
        return 0;
    }
    const __m256 v_floor = _mm256_set1_ps(kWeightFloor);
    const __m256 v_zero = _mm256_setzero_ps();
    const __m256 v_255 = _mm256_set1_ps(255.0f);
    int64_t x = 0;

    if (channels == 1) {
        for (; x + 8 <= width; x += 8) {
            const __m256 denom = _mm256_max_ps(_mm256_loadu_ps(weight_sum + x), v_floor);
            const __m256 val = _mm256_div_ps(_mm256_loadu_ps(accum + x), denom);
            if constexpr (std::is_same_v<T, uint8_t>) {
                store8_u8_rounded_clamped(out + x, val, v_zero, v_255);
            } else {
                _mm256_storeu_ps(out + x, _mm256_min_ps(_mm256_max_ps(val, v_zero), v_255));
            }
        }
    } else {
        const __m256i idx0 = _mm256_setr_epi32(0, 0, 0, 1, 1, 1, 2, 2);
        const __m256i idx1 = _mm256_setr_epi32(2, 3, 3, 3, 4, 4, 4, 5);
        const __m256i idx2 = _mm256_setr_epi32(5, 5, 6, 6, 6, 7, 7, 7);
        for (; x + 8 <= width; x += 8) {
            const __m256 denom = _mm256_max_ps(_mm256_loadu_ps(weight_sum + x), v_floor);
            const __m256 d0 = _mm256_permutevar8x32_ps(denom, idx0);
            const __m256 d1 = _mm256_permutevar8x32_ps(denom, idx1);
            const __m256 d2 = _mm256_permutevar8x32_ps(denom, idx2);

            const int64_t off = x * 3;
            const __m256 val0 = _mm256_div_ps(_mm256_loadu_ps(accum + off), d0);
            const __m256 val1 = _mm256_div_ps(_mm256_loadu_ps(accum + off + 8), d1);
            const __m256 val2 = _mm256_div_ps(_mm256_loadu_ps(accum + off + 16), d2);
            if constexpr (std::is_same_v<T, uint8_t>) {
                store8_u8_rounded_clamped(out + off, val0, v_zero, v_255);
                store8_u8_rounded_clamped(out + off + 8, val1, v_zero, v_255);
                store8_u8_rounded_clamped(out + off + 16, val2, v_zero, v_255);
            } else {
                _mm256_storeu_ps(out + off, _mm256_min_ps(_mm256_max_ps(val0, v_zero), v_255));
                _mm256_storeu_ps(out + off + 8, _mm256_min_ps(_mm256_max_ps(val1, v_zero), v_255));
                _mm256_storeu_ps(out + off + 16, _mm256_min_ps(_mm256_max_ps(val2, v_zero), v_255));
            }
        }
    }
    return x;
}

}  // namespace

int64_t gray_row_u8_avx2(const uint8_t* row, int64_t width, int64_t channels,
                         float scale, float* out) {
    return gray_row_impl(row, width, channels, scale, out);
}

int64_t gray_row_u16_avx2(const uint16_t* row, int64_t width, int64_t channels,
                          float scale, float* out) {
    return gray_row_impl(row, width, channels, scale, out);
}

int64_t gray_row_f32_avx2(const float* row, int64_t width, int64_t channels,
                          float scale, float* out) {
    return gray_row_impl(row, width, channels, scale, out);
}

int64_t down2_row_f32_avx2(const float* top, const float* bottom, int64_t sw,
                           int64_t dw, float* out) {
    const int64_t full_pairs = std::min(dw, sw / 2);
    const __m256 v_quarter = _mm256_set1_ps(0.25f);
    int64_t rx = 0;
    for (; rx + 8 <= full_pairs; rx += 8) {
        const int64_t sx = 2 * rx;
        const __m256 t0 = _mm256_loadu_ps(top + sx);
        const __m256 t1 = _mm256_loadu_ps(top + sx + 8);
        const __m256 b0 = _mm256_loadu_ps(bottom + sx);
        const __m256 b1 = _mm256_loadu_ps(bottom + sx + 8);
        const __m256 t_even = _mm256_shuffle_ps(t0, t1, _MM_SHUFFLE(2, 0, 2, 0));
        const __m256 t_odd = _mm256_shuffle_ps(t0, t1, _MM_SHUFFLE(3, 1, 3, 1));
        const __m256 b_even = _mm256_shuffle_ps(b0, b1, _MM_SHUFFLE(2, 0, 2, 0));
        const __m256 b_odd = _mm256_shuffle_ps(b0, b1, _MM_SHUFFLE(3, 1, 3, 1));
        const __m256 sum = _mm256_add_ps(_mm256_add_ps(_mm256_add_ps(t_even, t_odd), b_even), b_odd);
        const __m256 avg = _mm256_mul_ps(sum, v_quarter);
        const __m256 ordered = _mm256_castpd_ps(_mm256_permute4x64_pd(_mm256_castps_pd(avg), 0xD8));
        _mm256_storeu_ps(out + rx, ordered);
    }
    return rx;
}

int64_t fuse_row_u8_avx2(const uint8_t* src, int64_t width, int64_t channels,
                         float scale, const float* score, float* max_score,
                         float* weight_sum, float* accum, bool first) {
    return fuse_row_impl(src, width, channels, scale, score, max_score, weight_sum, accum, first);
}

int64_t fuse_row_u16_avx2(const uint16_t* src, int64_t width, int64_t channels,
                          float scale, const float* score, float* max_score,
                          float* weight_sum, float* accum, bool first) {
    return fuse_row_impl(src, width, channels, scale, score, max_score, weight_sum, accum, first);
}

int64_t fuse_row_f32_avx2(const float* src, int64_t width, int64_t channels,
                          float scale, const float* score, float* max_score,
                          float* weight_sum, float* accum, bool first) {
    return fuse_row_impl(src, width, channels, scale, score, max_score, weight_sum, accum, first);
}

int64_t finalize_row_u8_avx2(const float* accum, const float* weight_sum,
                             uint8_t* out, int64_t width, int64_t channels) {
    return finalize_row_impl(accum, weight_sum, out, width, channels);
}

int64_t finalize_row_f32_avx2(const float* accum, const float* weight_sum,
                              float* out, int64_t width, int64_t channels) {
    return finalize_row_impl(accum, weight_sum, out, width, channels);
}

}  // namespace openfocus::weber

#else

namespace openfocus::weber {

int64_t gray_row_u8_avx2(const uint8_t*, int64_t, int64_t, float, float*) { return 0; }
int64_t gray_row_u16_avx2(const uint16_t*, int64_t, int64_t, float, float*) { return 0; }
int64_t gray_row_f32_avx2(const float*, int64_t, int64_t, float, float*) { return 0; }

int64_t down2_row_f32_avx2(const float*, const float*, int64_t, int64_t, float*) { return 0; }

int64_t fuse_row_u8_avx2(const uint8_t*, int64_t, int64_t, float, const float*,
                         float*, float*, float*, bool) { return 0; }
int64_t fuse_row_u16_avx2(const uint16_t*, int64_t, int64_t, float, const float*,
                          float*, float*, float*, bool) { return 0; }
int64_t fuse_row_f32_avx2(const float*, int64_t, int64_t, float, const float*,
                          float*, float*, float*, bool) { return 0; }

int64_t finalize_row_u8_avx2(const float*, const float*, uint8_t*, int64_t, int64_t) { return 0; }
int64_t finalize_row_f32_avx2(const float*, const float*, float*, int64_t, int64_t) { return 0; }

}  // namespace openfocus::weber

#endif
