#include "simd_avx2_common.hpp"
#include "simd_dispatch.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>

namespace openfocus {
namespace simd {

#if OPENFOCUS_X86_64

namespace {

inline uint16_t encode_weight_scalar(float strength, bool is_border, float w_scale) {
    if (is_border) {
        return 0;
    }
    const float scaled = strength * w_scale;
    if (scaled >= 65535.0f) {
        return 65535;
    }
    if (scaled <= 0.0f) {
        return 0;
    }
    return static_cast<uint16_t>(static_cast<int32_t>(scaled));
}

}  // namespace

void pyr_down_vertical_row_f32_avx2(
    const float* p0, const float* p1, const float* p2, const float* p3,
    float* dst, int64_t elems, float d0, float d1
) {
    const __m256 vd0 = _mm256_set1_ps(d0);
    const __m256 vd1 = _mm256_set1_ps(d1);
    int64_t i = 0;
    for (; i + 8 <= elems; i += 8) {
        __m256 v = _mm256_mul_ps(_mm256_loadu_ps(p0 + i), vd0);
        v = _mm256_add_ps(v, _mm256_mul_ps(_mm256_loadu_ps(p1 + i), vd1));
        v = _mm256_add_ps(v, _mm256_mul_ps(_mm256_loadu_ps(p2 + i), vd1));
        v = _mm256_add_ps(v, _mm256_mul_ps(_mm256_loadu_ps(p3 + i), vd0));
        _mm256_storeu_ps(dst + i, v);
    }
    for (; i < elems; ++i) {
        float v = p0[i] * d0;
        v += p1[i] * d1;
        v += p2[i] * d1;
        dst[i] = v + p3[i] * d0;
    }
}

namespace {

template <int Mode>
inline __m256 pyr_lo_avx2(
    const float* hr0, const float* hr1, const float* hr2, const float* hr3, const float* hr4,
    int64_t b, __m256 vw0, __m256 vw1, __m256 vw2, __m256 vw3, __m256 vw4, __m256 vzero
) {
    if constexpr (Mode == 0) {
        __m256 lo = _mm256_add_ps(
            _mm256_add_ps(
                _mm256_mul_ps(_mm256_loadu_ps(hr0 + b), vw0),
                _mm256_mul_ps(_mm256_loadu_ps(hr1 + b), vw1)),
            _mm256_mul_ps(_mm256_loadu_ps(hr2 + b), vw2));
        lo = _mm256_add_ps(lo, _mm256_mul_ps(_mm256_loadu_ps(hr3 + b), vw3));
        return _mm256_add_ps(lo, vzero);
    } else if constexpr (Mode == 1) {
        __m256 lo = _mm256_add_ps(
            _mm256_add_ps(vzero, _mm256_mul_ps(_mm256_loadu_ps(hr1 + b), vw1)),
            _mm256_mul_ps(_mm256_loadu_ps(hr2 + b), vw2));
        return _mm256_add_ps(
            _mm256_add_ps(lo, _mm256_mul_ps(_mm256_loadu_ps(hr3 + b), vw3)),
            _mm256_mul_ps(_mm256_loadu_ps(hr4 + b), vw4));
    } else {
        __m256 lo = _mm256_add_ps(
            _mm256_add_ps(
                _mm256_mul_ps(_mm256_loadu_ps(hr0 + b), vw0),
                _mm256_mul_ps(_mm256_loadu_ps(hr1 + b), vw1)),
            _mm256_mul_ps(_mm256_loadu_ps(hr2 + b), vw2));
        return _mm256_add_ps(
            _mm256_add_ps(lo, _mm256_mul_ps(_mm256_loadu_ps(hr3 + b), vw3)),
            _mm256_mul_ps(_mm256_loadu_ps(hr4 + b), vw4));
    }
}

template <int Mode>
inline float pyr_lo_scalar(
    const float* hr0, const float* hr1, const float* hr2, const float* hr3, const float* hr4,
    int64_t b, float w0, float w1, float w2, float w3, float w4
) {
    if constexpr (Mode == 0) {
        const float lo = (hr0[b] * w0 + hr1[b] * w1) + hr2[b] * w2;
        return (lo + hr3[b] * w3) + 0.0f;
    } else if constexpr (Mode == 1) {
        const float lo = (0.0f + hr1[b] * w1) + hr2[b] * w2;
        return (lo + hr3[b] * w3) + hr4[b] * w4;
    } else {
        const float lo = (hr0[b] * w0 + hr1[b] * w1) + hr2[b] * w2;
        return (lo + hr3[b] * w3) + hr4[b] * w4;
    }
}

inline void pyr_lo_pair_avx2(
    const float* hr0, const float* hr1, const float* hr2, const float* hr3, const float* hr4,
    int64_t b, __m256 ve0, __m256 ve1, __m256 ve2, __m256 ve3, __m256 vzero,
    __m256& lo_even, __m256& lo_odd
) {
    const __m256 h0 = _mm256_loadu_ps(hr0 + b);
    const __m256 h1 = _mm256_loadu_ps(hr1 + b);
    const __m256 h2 = _mm256_loadu_ps(hr2 + b);
    const __m256 h3 = _mm256_loadu_ps(hr3 + b);
    const __m256 h4 = _mm256_loadu_ps(hr4 + b);
    const __m256 m2 = _mm256_mul_ps(h2, ve2);

    __m256 le = _mm256_add_ps(_mm256_add_ps(_mm256_mul_ps(h0, ve0), _mm256_mul_ps(h1, ve1)), m2);
    lo_even = _mm256_add_ps(_mm256_add_ps(le, _mm256_mul_ps(h3, ve3)), vzero);

    __m256 lo = _mm256_add_ps(_mm256_add_ps(vzero, _mm256_mul_ps(h1, ve3)), m2);
    lo_odd = _mm256_add_ps(_mm256_add_ps(lo, _mm256_mul_ps(h3, ve1)), _mm256_mul_ps(h4, ve0));
}

inline __m128i encode_weights8_from_rgb24_avx2(
    __m256 v0, __m256 v1, __m256 v2,
    __m256 vabs, __m256 v_wscale, __m256 v_zero, __m256 v_65535
) {
    const __m256 a0 = _mm256_and_ps(v0, vabs);
    const __m256 a1 = _mm256_and_ps(v1, vabs);
    const __m256 a2 = _mm256_and_ps(v2, vabs);

    const __m256 p0 = _mm256_permute2f128_ps(a0, a1, 0x30);
    const __m256 p1 = _mm256_permute2f128_ps(a0, a2, 0x21);
    const __m256 p2 = _mm256_permute2f128_ps(a1, a2, 0x30);

    const __m256 vr = _mm256_blend_ps(
        _mm256_shuffle_ps(p0, p1, _MM_SHUFFLE(2, 2, 3, 0)),
        _mm256_permute_ps(p2, _MM_SHUFFLE(1, 1, 1, 1)), 0x88);
    const __m256 vg = _mm256_blend_ps(
        _mm256_shuffle_ps(p0, p2, _MM_SHUFFLE(2, 2, 1, 1)),
        _mm256_permute_ps(p1, _MM_SHUFFLE(3, 3, 0, 0)), 0x66);
    const __m256 vb = _mm256_blend_ps(
        _mm256_shuffle_ps(p1, p2, _MM_SHUFFLE(3, 0, 1, 1)),
        _mm256_permute_ps(p0, _MM_SHUFFLE(2, 2, 2, 2)), 0x11);

    const __m256 strength = _mm256_add_ps(_mm256_add_ps(vr, vg), vb);
    const __m256 scaled = _mm256_mul_ps(strength, v_wscale);
    __m256 clamped = _mm256_blendv_ps(v_zero, scaled, _mm256_cmp_ps(scaled, v_zero, _CMP_GT_OQ));
    clamped = _mm256_blendv_ps(clamped, v_65535, _mm256_cmp_ps(scaled, v_65535, _CMP_GE_OQ));
    const __m256i qi = _mm256_cvttps_epi32(clamped);
    const __m256i p16 = _mm256_permute4x64_epi64(_mm256_packus_epi32(qi, qi), 0xD8);
    return _mm256_castsi256_si128(p16);
}

template <bool RawU8>
inline __m256 load_raw8_scaled_avx2(const void* raw_row, int64_t b, __m256 vfac) {
    if constexpr (RawU8) {
        const uint8_t* r8 = static_cast<const uint8_t*>(raw_row);
        return _mm256_mul_ps(
            _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(r8 + b)))),
            vfac);
    } else {
        const uint16_t* r16 = static_cast<const uint16_t*>(raw_row);
        return _mm256_mul_ps(
            _mm256_cvtepi32_ps(_mm256_cvtepu16_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(r16 + b)))),
            vfac);
    }
}

inline void expand_win8_to_rgb24_masks_avx2(__m128i le8, __m256& m0, __m256& m1, __m256& m2) {
    const __m256 gt_ps = _mm256_castsi256_ps(
        _mm256_cvtepi16_epi32(_mm_cmpeq_epi16(le8, _mm_setzero_si128())));
    m0 = _mm256_permutevar8x32_ps(gt_ps, _mm256_setr_epi32(0, 0, 0, 1, 1, 1, 2, 2));
    m1 = _mm256_permutevar8x32_ps(gt_ps, _mm256_setr_epi32(2, 3, 3, 3, 4, 4, 4, 5));
    m2 = _mm256_permutevar8x32_ps(gt_ps, _mm256_setr_epi32(5, 5, 6, 6, 6, 7, 7, 7));
}

template <int Mode>
void pyr_reconstruct_row_mode_avx2(
    const float* hr0, const float* hr1, const float* hr2, const float* hr3, const float* hr4,
    float* tr, int64_t elems,
    float w0, float w1, float w2, float w3, float w4, float point_one
) {
    const __m256 vw0 = _mm256_set1_ps(w0);
    const __m256 vw1 = _mm256_set1_ps(w1);
    const __m256 vw2 = _mm256_set1_ps(w2);
    const __m256 vw3 = _mm256_set1_ps(w3);
    const __m256 vw4 = _mm256_set1_ps(w4);
    (void)point_one;
    const __m256 vzero = _mm256_setzero_ps();

    int64_t i = 0;
    for (; i + 8 <= elems; i += 8) {
        const __m256 lo = pyr_lo_avx2<Mode>(hr0, hr1, hr2, hr3, hr4, i, vw0, vw1, vw2, vw3, vw4, vzero);
        const __m256 t = _mm256_loadu_ps(tr + i);
        _mm256_storeu_ps(tr + i, _mm256_add_ps(t, lo));
    }
    for (; i < elems; ++i) {
        const float lo = pyr_lo_scalar<Mode>(hr0, hr1, hr2, hr3, hr4, i, w0, w1, w2, w3, w4);
        tr[i] = tr[i] + lo;
    }
}

}

void pyr_reconstruct_row_f32_avx2(
    const float* hr0, const float* hr1, const float* hr2, const float* hr3, const float* hr4,
    float* tr, int64_t elems,
    float w0, float w1, float w2, float w3, float w4, float point_one
) {
    if (w4 == 0.0f) {
        pyr_reconstruct_row_mode_avx2<0>(hr0, hr1, hr2, hr3, hr4, tr, elems, w0, w1, w2, w3, w4, point_one);
    } else if (w0 == 0.0f) {
        pyr_reconstruct_row_mode_avx2<1>(hr0, hr1, hr2, hr3, hr4, tr, elems, w0, w1, w2, w3, w4, point_one);
    } else {
        pyr_reconstruct_row_mode_avx2<2>(hr0, hr1, hr2, hr3, hr4, tr, elems, w0, w1, w2, w3, w4, point_one);
    }
}

void pyr_reconstruct_pair_f32_avx2(
    const float* hr0, const float* hr1, const float* hr2, const float* hr3, const float* hr4,
    float* tr_even, float* tr_odd, int64_t elems,
    float e0, float e1, float e2, float e3, float point_one
) {
    const __m256 ve0 = _mm256_set1_ps(e0);
    const __m256 ve1 = _mm256_set1_ps(e1);
    const __m256 ve2 = _mm256_set1_ps(e2);
    const __m256 ve3 = _mm256_set1_ps(e3);
    (void)point_one;
    const __m256 vzero = _mm256_setzero_ps();

    int64_t i = 0;
    for (; i + 8 <= elems; i += 8) {
        __m256 lo_e, lo_o;
        pyr_lo_pair_avx2(hr0, hr1, hr2, hr3, hr4, i, ve0, ve1, ve2, ve3, vzero, lo_e, lo_o);

        _mm256_storeu_ps(tr_even + i, _mm256_add_ps(_mm256_loadu_ps(tr_even + i), lo_e));
        _mm256_storeu_ps(tr_odd + i, _mm256_add_ps(_mm256_loadu_ps(tr_odd + i), lo_o));
    }
    for (; i < elems; ++i) {
        float lo_e = ((hr0[i] * e0 + hr1[i] * e1) + hr2[i] * e2) + hr3[i] * e3 + 0.0f;
        tr_even[i] = tr_even[i] + lo_e;

        float lo_o = ((0.0f + hr1[i] * e3) + hr2[i] * e2) + hr3[i] * e1 + hr4[i] * e0;
        tr_odd[i] = tr_odd[i] + lo_o;
    }
}

namespace {

template <int Mode, bool OutU8>
void pyr_reconstruct_output_row_impl_avx2(
    const float* hr0, const float* hr1, const float* hr2, const float* hr3, const float* hr4,
    const float* tr, void* out_row, int64_t elems,
    float w0, float w1, float w2, float w3, float w4, float point_one
) {
    constexpr float kInv257 = static_cast<float>(1.0 / 257.0);
    const __m256 vw0 = _mm256_set1_ps(w0);
    const __m256 vw1 = _mm256_set1_ps(w1);
    const __m256 vw2 = _mm256_set1_ps(w2);
    const __m256 vw3 = _mm256_set1_ps(w3);
    const __m256 vw4 = _mm256_set1_ps(w4);
    (void)point_one;
    const __m256 vzero = _mm256_setzero_ps();
    const __m256 vone = _mm256_set1_ps(1.0f);
    const __m256 v65535 = _mm256_set1_ps(65535.0f);
    const __m256 vinv257 = _mm256_set1_ps(kInv257);

    uint8_t* d8 = static_cast<uint8_t*>(out_row);
    float* df = static_cast<float*>(out_row);

    int64_t i = 0;
    for (; i + 8 <= elems; i += 8) {
        const __m256 lo = pyr_lo_avx2<Mode>(hr0, hr1, hr2, hr3, hr4, i, vw0, vw1, vw2, vw3, vw4, vzero);
        __m256 val = _mm256_add_ps(_mm256_loadu_ps(tr + i), lo);
        val = _mm256_blendv_ps(val, vzero, _mm256_cmp_ps(val, vzero, _CMP_LT_OQ));
        val = _mm256_blendv_ps(val, vone, _mm256_cmp_ps(val, vone, _CMP_GT_OQ));
        if constexpr (OutU8) {
            const __m256i q = _mm256_srli_epi32(_mm256_cvttps_epi32(_mm256_mul_ps(val, v65535)), 8);
            const __m256i p16 = _mm256_permute4x64_epi64(_mm256_packs_epi32(q, q), 0xD8);
            const __m128i p8 = _mm_packus_epi16(_mm256_castsi256_si128(p16), _mm256_castsi256_si128(p16));
            _mm_storel_epi64(reinterpret_cast<__m128i*>(d8 + i), p8);
        } else {
            const __m256 rounded = _mm256_round_ps(
                _mm256_mul_ps(val, v65535), _MM_FROUND_CUR_DIRECTION | _MM_FROUND_NO_EXC);
            _mm256_storeu_ps(df + i, _mm256_mul_ps(rounded, vinv257));
        }
    }
    for (; i < elems; ++i) {
        const float lo = pyr_lo_scalar<Mode>(hr0, hr1, hr2, hr3, hr4, i, w0, w1, w2, w3, w4);
        const float raw_val = tr[i] + lo;
        const float v = raw_val < 0.0f ? 0.0f : (raw_val > 1.0f ? 1.0f : raw_val);
        if constexpr (OutU8) {
            d8[i] = static_cast<uint8_t>(static_cast<int32_t>(v * 65535.0f) >> 8);
        } else {
            df[i] = std::nearbyintf(v * 65535.0f) * kInv257;
        }
    }
}

template <bool OutU8>
void pyr_reconstruct_output_pair_impl_avx2(
    const float* hr0, const float* hr1, const float* hr2, const float* hr3, const float* hr4,
    const float* tr_even, const float* tr_odd,
    void* out_even, void* out_odd, int64_t elems,
    float e0, float e1, float e2, float e3, float point_one
) {
    constexpr float kInv257 = static_cast<float>(1.0 / 257.0);
    const __m256 ve0 = _mm256_set1_ps(e0);
    const __m256 ve1 = _mm256_set1_ps(e1);
    const __m256 ve2 = _mm256_set1_ps(e2);
    const __m256 ve3 = _mm256_set1_ps(e3);
    (void)point_one;
    const __m256 vzero = _mm256_setzero_ps();
    const __m256 vone = _mm256_set1_ps(1.0f);
    const __m256 v65535 = _mm256_set1_ps(65535.0f);
    const __m256 vinv257 = _mm256_set1_ps(kInv257);

    uint8_t* d8_e = static_cast<uint8_t*>(out_even);
    uint8_t* d8_o = static_cast<uint8_t*>(out_odd);
    float* df_e = static_cast<float*>(out_even);
    float* df_o = static_cast<float*>(out_odd);

    int64_t i = 0;
    for (; i + 8 <= elems; i += 8) {
        __m256 lo_e, lo_o;
        pyr_lo_pair_avx2(hr0, hr1, hr2, hr3, hr4, i, ve0, ve1, ve2, ve3, vzero, lo_e, lo_o);

        __m256 ve = _mm256_add_ps(_mm256_loadu_ps(tr_even + i), lo_e);
        ve = _mm256_blendv_ps(ve, vzero, _mm256_cmp_ps(ve, vzero, _CMP_LT_OQ));
        ve = _mm256_blendv_ps(ve, vone, _mm256_cmp_ps(ve, vone, _CMP_GT_OQ));

        __m256 vo = _mm256_add_ps(_mm256_loadu_ps(tr_odd + i), lo_o);
        vo = _mm256_blendv_ps(vo, vzero, _mm256_cmp_ps(vo, vzero, _CMP_LT_OQ));
        vo = _mm256_blendv_ps(vo, vone, _mm256_cmp_ps(vo, vone, _CMP_GT_OQ));

        if constexpr (OutU8) {
            const __m256i qe = _mm256_srli_epi32(_mm256_cvttps_epi32(_mm256_mul_ps(ve, v65535)), 8);
            const __m256i p16e = _mm256_permute4x64_epi64(_mm256_packs_epi32(qe, qe), 0xD8);
            const __m128i p8e = _mm_packus_epi16(_mm256_castsi256_si128(p16e), _mm256_castsi256_si128(p16e));
            _mm_storel_epi64(reinterpret_cast<__m128i*>(d8_e + i), p8e);

            const __m256i qo = _mm256_srli_epi32(_mm256_cvttps_epi32(_mm256_mul_ps(vo, v65535)), 8);
            const __m256i p16o = _mm256_permute4x64_epi64(_mm256_packs_epi32(qo, qo), 0xD8);
            const __m128i p8o = _mm_packus_epi16(_mm256_castsi256_si128(p16o), _mm256_castsi256_si128(p16o));
            _mm_storel_epi64(reinterpret_cast<__m128i*>(d8_o + i), p8o);
        } else {
            const __m256 re = _mm256_round_ps(
                _mm256_mul_ps(ve, v65535), _MM_FROUND_CUR_DIRECTION | _MM_FROUND_NO_EXC);
            _mm256_storeu_ps(df_e + i, _mm256_mul_ps(re, vinv257));

            const __m256 ro = _mm256_round_ps(
                _mm256_mul_ps(vo, v65535), _MM_FROUND_CUR_DIRECTION | _MM_FROUND_NO_EXC);
            _mm256_storeu_ps(df_o + i, _mm256_mul_ps(ro, vinv257));
        }
    }
    for (; i < elems; ++i) {
        float lo_e = ((hr0[i] * e0 + hr1[i] * e1) + hr2[i] * e2) + hr3[i] * e3 + 0.0f;
        const float rve = tr_even[i] + lo_e;
        const float ve = rve < 0.0f ? 0.0f : (rve > 1.0f ? 1.0f : rve);

        float lo_o = ((0.0f + hr1[i] * e3) + hr2[i] * e2) + hr3[i] * e1 + hr4[i] * e0;
        const float rvo = tr_odd[i] + lo_o;
        const float vo = rvo < 0.0f ? 0.0f : (rvo > 1.0f ? 1.0f : rvo);

        if constexpr (OutU8) {
            d8_e[i] = static_cast<uint8_t>(static_cast<int32_t>(ve * 65535.0f) >> 8);
            d8_o[i] = static_cast<uint8_t>(static_cast<int32_t>(vo * 65535.0f) >> 8);
        } else {
            df_e[i] = std::nearbyintf(ve * 65535.0f) * kInv257;
            df_o[i] = std::nearbyintf(vo * 65535.0f) * kInv257;
        }
    }
}

}

void pyr_reconstruct_output_row_avx2(
    const float* hr0, const float* hr1, const float* hr2, const float* hr3, const float* hr4,
    const float* tr, void* out_row, bool is_u8, int64_t elems,
    float w0, float w1, float w2, float w3, float w4, float point_one
) {
    if (is_u8) {
        if (w4 == 0.0f) {
            pyr_reconstruct_output_row_impl_avx2<0, true>(hr0, hr1, hr2, hr3, hr4, tr, out_row, elems, w0, w1, w2, w3, w4, point_one);
        } else if (w0 == 0.0f) {
            pyr_reconstruct_output_row_impl_avx2<1, true>(hr0, hr1, hr2, hr3, hr4, tr, out_row, elems, w0, w1, w2, w3, w4, point_one);
        } else {
            pyr_reconstruct_output_row_impl_avx2<2, true>(hr0, hr1, hr2, hr3, hr4, tr, out_row, elems, w0, w1, w2, w3, w4, point_one);
        }
    } else {
        if (w4 == 0.0f) {
            pyr_reconstruct_output_row_impl_avx2<0, false>(hr0, hr1, hr2, hr3, hr4, tr, out_row, elems, w0, w1, w2, w3, w4, point_one);
        } else if (w0 == 0.0f) {
            pyr_reconstruct_output_row_impl_avx2<1, false>(hr0, hr1, hr2, hr3, hr4, tr, out_row, elems, w0, w1, w2, w3, w4, point_one);
        } else {
            pyr_reconstruct_output_row_impl_avx2<2, false>(hr0, hr1, hr2, hr3, hr4, tr, out_row, elems, w0, w1, w2, w3, w4, point_one);
        }
    }
}

void pyr_reconstruct_output_pair_avx2(
    const float* hr0, const float* hr1, const float* hr2, const float* hr3, const float* hr4,
    const float* tr_even, const float* tr_odd,
    void* out_even, void* out_odd, bool is_u8, int64_t elems,
    float e0, float e1, float e2, float e3, float point_one
) {
    if (is_u8) {
        pyr_reconstruct_output_pair_impl_avx2<true>(
            hr0, hr1, hr2, hr3, hr4, tr_even, tr_odd, out_even, out_odd, elems, e0, e1, e2, e3, point_one);
    } else {
        pyr_reconstruct_output_pair_impl_avx2<false>(
            hr0, hr1, hr2, hr3, hr4, tr_even, tr_odd, out_even, out_odd, elems, e0, e1, e2, e3, point_one);
    }
}

namespace {

template <int Mode>
void pyr_detail_out_weight_row_avx2(
    const float* hr0, const float* hr1, const float* hr2, const float* hr3, const float* hr4,
    const float* src_row, float* dst_row, uint16_t* w_row, int64_t width,
    float w0, float w1, float w2, float w3, float w4, float point_one,
    float w_scale, bool y_border
) {
    const __m256 vw0 = _mm256_set1_ps(w0);
    const __m256 vw1 = _mm256_set1_ps(w1);
    const __m256 vw2 = _mm256_set1_ps(w2);
    const __m256 vw3 = _mm256_set1_ps(w3);
    const __m256 vw4 = _mm256_set1_ps(w4);
    (void)point_one;
    const __m256 vabs = _mm256_castsi256_ps(_mm256_set1_epi32(0x7fffffff));
    const __m256 v_wscale = _mm256_set1_ps(w_scale);
    const __m256 v_zero = _mm256_setzero_ps();
    const __m256 v_65535 = _mm256_set1_ps(65535.0f);

    int64_t x = 0;
    for (; x + 8 <= width; x += 8) {
        const int64_t off = x * 3;
        const __m256 lo0 = pyr_lo_avx2<Mode>(hr0, hr1, hr2, hr3, hr4, off, vw0, vw1, vw2, vw3, vw4, v_zero);
        const __m256 lo1 = pyr_lo_avx2<Mode>(hr0, hr1, hr2, hr3, hr4, off + 8, vw0, vw1, vw2, vw3, vw4, v_zero);
        const __m256 lo2 = pyr_lo_avx2<Mode>(hr0, hr1, hr2, hr3, hr4, off + 16, vw0, vw1, vw2, vw3, vw4, v_zero);

        const __m256 v0 = _mm256_sub_ps(_mm256_loadu_ps(src_row + off), lo0);
        const __m256 v1 = _mm256_sub_ps(_mm256_loadu_ps(src_row + off + 8), lo1);
        const __m256 v2 = _mm256_sub_ps(_mm256_loadu_ps(src_row + off + 16), lo2);

        _mm256_storeu_ps(dst_row + off, v0);
        _mm256_storeu_ps(dst_row + off + 8, v1);
        _mm256_storeu_ps(dst_row + off + 16, v2);

        if (!y_border) {
            const __m128i w8 = encode_weights8_from_rgb24_avx2(v0, v1, v2, vabs, v_wscale, v_zero, v_65535);
            _mm_storeu_si128(reinterpret_cast<__m128i*>(w_row + x), w8);
        }
    }
    for (; x < width; ++x) {
        const int64_t off3 = x * 3;
        const float lo0 = pyr_lo_scalar<Mode>(hr0, hr1, hr2, hr3, hr4, off3, w0, w1, w2, w3, w4);
        const float lo1 = pyr_lo_scalar<Mode>(hr0, hr1, hr2, hr3, hr4, off3 + 1, w0, w1, w2, w3, w4);
        const float lo2 = pyr_lo_scalar<Mode>(hr0, hr1, hr2, hr3, hr4, off3 + 2, w0, w1, w2, w3, w4);
        const float v0 = src_row[off3] - lo0;
        const float v1 = src_row[off3 + 1] - lo1;
        const float v2 = src_row[off3 + 2] - lo2;
        dst_row[off3] = v0;
        dst_row[off3 + 1] = v1;
        dst_row[off3 + 2] = v2;
        if (!y_border) {
            const float strength = (std::abs(v0) + std::abs(v1)) + std::abs(v2);
            w_row[x] = encode_weight_scalar(strength, false, w_scale);
        }
    }
    if (y_border) {
        std::memset(w_row, 0, static_cast<size_t>(width) * sizeof(uint16_t));
    } else if (width > 2) {
        w_row[0] = 0;
        w_row[width - 1] = 0;
    }
}

void pyr_detail_out_weight_pair_avx2(
    const float* hr0, const float* hr1, const float* hr2, const float* hr3, const float* hr4,
    const float* src_even, const float* src_odd,
    float* dst_even, float* dst_odd,
    uint16_t* w_even, uint16_t* w_odd, int64_t width,
    float e0, float e1, float e2, float e3, float point_one, float w_scale
) {
    const __m256 ve0 = _mm256_set1_ps(e0);
    const __m256 ve1 = _mm256_set1_ps(e1);
    const __m256 ve2 = _mm256_set1_ps(e2);
    const __m256 ve3 = _mm256_set1_ps(e3);
    (void)point_one;
    const __m256 vabs = _mm256_castsi256_ps(_mm256_set1_epi32(0x7fffffff));
    const __m256 v_wscale = _mm256_set1_ps(w_scale);
    const __m256 v_zero = _mm256_setzero_ps();
    const __m256 v_65535 = _mm256_set1_ps(65535.0f);

    int64_t x = 0;
    for (; x + 8 <= width; x += 8) {
        const int64_t off = x * 3;
        __m256 le0, lo0, le1, lo1, le2, lo2;
        pyr_lo_pair_avx2(hr0, hr1, hr2, hr3, hr4, off, ve0, ve1, ve2, ve3, v_zero, le0, lo0);
        pyr_lo_pair_avx2(hr0, hr1, hr2, hr3, hr4, off + 8, ve0, ve1, ve2, ve3, v_zero, le1, lo1);
        pyr_lo_pair_avx2(hr0, hr1, hr2, hr3, hr4, off + 16, ve0, ve1, ve2, ve3, v_zero, le2, lo2);

        const __m256 ve_0 = _mm256_sub_ps(_mm256_loadu_ps(src_even + off), le0);
        const __m256 ve_1 = _mm256_sub_ps(_mm256_loadu_ps(src_even + off + 8), le1);
        const __m256 ve_2 = _mm256_sub_ps(_mm256_loadu_ps(src_even + off + 16), le2);
        _mm256_storeu_ps(dst_even + off, ve_0);
        _mm256_storeu_ps(dst_even + off + 8, ve_1);
        _mm256_storeu_ps(dst_even + off + 16, ve_2);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(w_even + x),
                         encode_weights8_from_rgb24_avx2(ve_0, ve_1, ve_2, vabs, v_wscale, v_zero, v_65535));

        const __m256 vo_0 = _mm256_sub_ps(_mm256_loadu_ps(src_odd + off), lo0);
        const __m256 vo_1 = _mm256_sub_ps(_mm256_loadu_ps(src_odd + off + 8), lo1);
        const __m256 vo_2 = _mm256_sub_ps(_mm256_loadu_ps(src_odd + off + 16), lo2);
        _mm256_storeu_ps(dst_odd + off, vo_0);
        _mm256_storeu_ps(dst_odd + off + 8, vo_1);
        _mm256_storeu_ps(dst_odd + off + 16, vo_2);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(w_odd + x),
                         encode_weights8_from_rgb24_avx2(vo_0, vo_1, vo_2, vabs, v_wscale, v_zero, v_65535));
    }
    for (; x < width; ++x) {
        const int64_t off3 = x * 3;
        const float le0 = ((hr0[off3] * e0 + hr1[off3] * e1) + hr2[off3] * e2) + hr3[off3] * e3 + 0.0f;
        const float le1 = ((hr0[off3 + 1] * e0 + hr1[off3 + 1] * e1) + hr2[off3 + 1] * e2) + hr3[off3 + 1] * e3 + 0.0f;
        const float le2 = ((hr0[off3 + 2] * e0 + hr1[off3 + 2] * e1) + hr2[off3 + 2] * e2) + hr3[off3 + 2] * e3 + 0.0f;
        const float ve0_s = src_even[off3] - le0;
        const float ve1_s = src_even[off3 + 1] - le1;
        const float ve2_s = src_even[off3 + 2] - le2;
        dst_even[off3] = ve0_s;
        dst_even[off3 + 1] = ve1_s;
        dst_even[off3 + 2] = ve2_s;
        w_even[x] = encode_weight_scalar((std::abs(ve0_s) + std::abs(ve1_s)) + std::abs(ve2_s), false, w_scale);

        const float lo0 = ((0.0f + hr1[off3] * e3) + hr2[off3] * e2) + hr3[off3] * e1 + hr4[off3] * e0;
        const float lo1 = ((0.0f + hr1[off3 + 1] * e3) + hr2[off3 + 1] * e2) + hr3[off3 + 1] * e1 + hr4[off3 + 1] * e0;
        const float lo2 = ((0.0f + hr1[off3 + 2] * e3) + hr2[off3 + 2] * e2) + hr3[off3 + 2] * e1 + hr4[off3 + 2] * e0;
        const float vo0_s = src_odd[off3] - lo0;
        const float vo1_s = src_odd[off3 + 1] - lo1;
        const float vo2_s = src_odd[off3 + 2] - lo2;
        dst_odd[off3] = vo0_s;
        dst_odd[off3 + 1] = vo1_s;
        dst_odd[off3 + 2] = vo2_s;
        w_odd[x] = encode_weight_scalar((std::abs(vo0_s) + std::abs(vo1_s)) + std::abs(vo2_s), false, w_scale);
    }
    if (width > 2) {
        w_even[0] = 0;
        w_even[width - 1] = 0;
        w_odd[0] = 0;
        w_odd[width - 1] = 0;
    }
}

template <int Mode>
void pyr_detail_unfiltered_merge_impl_avx2(
    const float* hr0, const float* hr1, const float* hr2, const float* hr3, const float* hr4,
    const float* fine_row, float* acc_row, uint16_t* best_row, uint16_t* win_row,
    int64_t width, uint16_t index, bool first,
    float w0, float w1, float w2, float w3, float w4, float point_one,
    float w_scale, bool y_border
) {
    if (first) {
        pyr_detail_out_weight_row_avx2<Mode>(
            hr0, hr1, hr2, hr3, hr4, fine_row, acc_row, best_row, width,
            w0, w1, w2, w3, w4, point_one, w_scale, y_border);
        if (win_row != nullptr) {
            std::fill_n(win_row, width, index);
        }
        return;
    }
    if (y_border) {
        return;
    }
    const __m256 vw0 = _mm256_set1_ps(w0);
    const __m256 vw1 = _mm256_set1_ps(w1);
    const __m256 vw2 = _mm256_set1_ps(w2);
    const __m256 vw3 = _mm256_set1_ps(w3);
    const __m256 vw4 = _mm256_set1_ps(w4);
    (void)point_one;
    const __m256 vabs = _mm256_castsi256_ps(_mm256_set1_epi32(0x7fffffff));
    const __m256 v_wscale = _mm256_set1_ps(w_scale);
    const __m256 v_zero = _mm256_setzero_ps();
    const __m256 v_65535 = _mm256_set1_ps(65535.0f);
    const __m128i v_ones = _mm_set1_epi32(-1);
    const __m128i v_idx = _mm_set1_epi16(static_cast<int16_t>(index));

    int64_t x = 0;
    for (; x + 8 <= width; x += 8) {
        const int64_t off = x * 3;
        const __m256 lo0 = pyr_lo_avx2<Mode>(hr0, hr1, hr2, hr3, hr4, off, vw0, vw1, vw2, vw3, vw4, v_zero);
        const __m256 lo1 = pyr_lo_avx2<Mode>(hr0, hr1, hr2, hr3, hr4, off + 8, vw0, vw1, vw2, vw3, vw4, v_zero);
        const __m256 lo2 = pyr_lo_avx2<Mode>(hr0, hr1, hr2, hr3, hr4, off + 16, vw0, vw1, vw2, vw3, vw4, v_zero);

        const __m256 v0 = _mm256_sub_ps(_mm256_loadu_ps(fine_row + off), lo0);
        const __m256 v1 = _mm256_sub_ps(_mm256_loadu_ps(fine_row + off + 8), lo1);
        const __m256 v2 = _mm256_sub_ps(_mm256_loadu_ps(fine_row + off + 16), lo2);

        __m128i w8 = encode_weights8_from_rgb24_avx2(v0, v1, v2, vabs, v_wscale, v_zero, v_65535);
        if (width > 2) {
            if (x == 0) {
                w8 = _mm_insert_epi16(w8, 0, 0);
            }
            if (x + 8 == width) {
                w8 = _mm_insert_epi16(w8, 0, 7);
            }
        }
        const __m128i b8 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(best_row + x));
        const __m128i mx8 = _mm_max_epu16(w8, b8);
        const __m128i le8 = _mm_cmpeq_epi16(mx8, b8);
        if (_mm_testc_si128(le8, v_ones)) {
            continue;
        }
        _mm_storeu_si128(reinterpret_cast<__m128i*>(best_row + x), mx8);
        if (win_row != nullptr) {
            const __m128i prev_w = _mm_loadu_si128(reinterpret_cast<const __m128i*>(win_row + x));
            _mm_storeu_si128(reinterpret_cast<__m128i*>(win_row + x),
                             _mm_blendv_epi8(prev_w, v_idx, _mm_andnot_si128(le8, v_ones)));
        }
        if (_mm_testz_si128(le8, le8)) {
            _mm256_storeu_ps(acc_row + off, v0);
            _mm256_storeu_ps(acc_row + off + 8, v1);
            _mm256_storeu_ps(acc_row + off + 16, v2);
        } else {
            __m256 m0, m1, m2;
            expand_win8_to_rgb24_masks_avx2(le8, m0, m1, m2);
            _mm256_storeu_ps(acc_row + off, _mm256_blendv_ps(_mm256_loadu_ps(acc_row + off), v0, m0));
            _mm256_storeu_ps(acc_row + off + 8, _mm256_blendv_ps(_mm256_loadu_ps(acc_row + off + 8), v1, m1));
            _mm256_storeu_ps(acc_row + off + 16, _mm256_blendv_ps(_mm256_loadu_ps(acc_row + off + 16), v2, m2));
        }
    }
    for (; x < width; ++x) {
        const bool x_border = (width > 2) && (x == 0 || x == width - 1);
        if (x_border) {
            continue;
        }
        const int64_t off3 = x * 3;
        const float lo0 = pyr_lo_scalar<Mode>(hr0, hr1, hr2, hr3, hr4, off3, w0, w1, w2, w3, w4);
        const float lo1 = pyr_lo_scalar<Mode>(hr0, hr1, hr2, hr3, hr4, off3 + 1, w0, w1, w2, w3, w4);
        const float lo2 = pyr_lo_scalar<Mode>(hr0, hr1, hr2, hr3, hr4, off3 + 2, w0, w1, w2, w3, w4);
        const float v0 = fine_row[off3] - lo0;
        const float v1 = fine_row[off3 + 1] - lo1;
        const float v2 = fine_row[off3 + 2] - lo2;
        const uint16_t wval = encode_weight_scalar((std::abs(v0) + std::abs(v1)) + std::abs(v2), false, w_scale);
        if (wval > best_row[x]) {
            best_row[x] = wval;
            if (win_row != nullptr) {
                win_row[x] = index;
            }
            acc_row[off3] = v0;
            acc_row[off3 + 1] = v1;
            acc_row[off3 + 2] = v2;
        }
    }
}

}

void pyr_detail_weight_3c_f32_avx2(
    const float* hr0, const float* hr1, const float* hr2, const float* hr3, const float* hr4,
    float* target_row, uint16_t* w_row, int64_t width,
    float w0, float w1, float w2, float w3, float w4, float point_one,
    float w_scale, bool y_border
) {
    if (w4 == 0.0f) {
        pyr_detail_out_weight_row_avx2<0>(hr0, hr1, hr2, hr3, hr4, target_row, target_row, w_row, width, w0, w1, w2, w3, w4, point_one, w_scale, y_border);
    } else if (w0 == 0.0f) {
        pyr_detail_out_weight_row_avx2<1>(hr0, hr1, hr2, hr3, hr4, target_row, target_row, w_row, width, w0, w1, w2, w3, w4, point_one, w_scale, y_border);
    } else {
        pyr_detail_out_weight_row_avx2<2>(hr0, hr1, hr2, hr3, hr4, target_row, target_row, w_row, width, w0, w1, w2, w3, w4, point_one, w_scale, y_border);
    }
}

void pyr_detail_weight_3c_pair_f32_avx2(
    const float* hr0, const float* hr1, const float* hr2, const float* hr3, const float* hr4,
    float* target_even, float* target_odd,
    uint16_t* w_even, uint16_t* w_odd, int64_t width,
    float e0, float e1, float e2, float e3, float point_one, float w_scale
) {
    pyr_detail_out_weight_pair_avx2(
        hr0, hr1, hr2, hr3, hr4, target_even, target_odd, target_even, target_odd,
        w_even, w_odd, width, e0, e1, e2, e3, point_one, w_scale);
}

void pyr_detail_first_3c_f32_avx2(
    const float* hr0, const float* hr1, const float* hr2, const float* hr3, const float* hr4,
    const float* fine_row, float* acc_row, uint16_t* best_row, int64_t width,
    float w0, float w1, float w2, float w3, float w4, float point_one,
    float w_scale, bool y_border
) {
    if (w4 == 0.0f) {
        pyr_detail_out_weight_row_avx2<0>(hr0, hr1, hr2, hr3, hr4, fine_row, acc_row, best_row, width, w0, w1, w2, w3, w4, point_one, w_scale, y_border);
    } else if (w0 == 0.0f) {
        pyr_detail_out_weight_row_avx2<1>(hr0, hr1, hr2, hr3, hr4, fine_row, acc_row, best_row, width, w0, w1, w2, w3, w4, point_one, w_scale, y_border);
    } else {
        pyr_detail_out_weight_row_avx2<2>(hr0, hr1, hr2, hr3, hr4, fine_row, acc_row, best_row, width, w0, w1, w2, w3, w4, point_one, w_scale, y_border);
    }
}

void pyr_detail_first_3c_pair_f32_avx2(
    const float* hr0, const float* hr1, const float* hr2, const float* hr3, const float* hr4,
    const float* fine_even, const float* fine_odd,
    float* acc_even, float* acc_odd,
    uint16_t* best_even, uint16_t* best_odd, int64_t width,
    float e0, float e1, float e2, float e3, float point_one, float w_scale
) {
    pyr_detail_out_weight_pair_avx2(
        hr0, hr1, hr2, hr3, hr4, fine_even, fine_odd, acc_even, acc_odd,
        best_even, best_odd, width, e0, e1, e2, e3, point_one, w_scale);
}

void pyr_detail_unfiltered_merge_3c_f32_avx2(
    const float* hr0, const float* hr1, const float* hr2, const float* hr3, const float* hr4,
    const float* fine_row, float* acc_row, uint16_t* best_row, uint16_t* win_row,
    int64_t width, uint16_t index, bool first,
    float w0, float w1, float w2, float w3, float w4, float point_one,
    float w_scale, bool y_border
) {
    if (w4 == 0.0f) {
        pyr_detail_unfiltered_merge_impl_avx2<0>(hr0, hr1, hr2, hr3, hr4, fine_row, acc_row, best_row, win_row, width, index, first, w0, w1, w2, w3, w4, point_one, w_scale, y_border);
    } else if (w0 == 0.0f) {
        pyr_detail_unfiltered_merge_impl_avx2<1>(hr0, hr1, hr2, hr3, hr4, fine_row, acc_row, best_row, win_row, width, index, first, w0, w1, w2, w3, w4, point_one, w_scale, y_border);
    } else {
        pyr_detail_unfiltered_merge_impl_avx2<2>(hr0, hr1, hr2, hr3, hr4, fine_row, acc_row, best_row, win_row, width, index, first, w0, w1, w2, w3, w4, point_one, w_scale, y_border);
    }
}

namespace {

template <int Mode, bool RawU8, bool WriteDetail>
void pyr_level0_from_raw_row_impl_avx2(
    const float* hr0, const float* hr1, const float* hr2, const float* hr3, const float* hr4,
    const void* raw_row, float* acc_row, uint16_t* w_row, int64_t width,
    float factor, float w0, float w1, float w2, float w3, float w4, float point_one,
    float w_scale, bool y_border
) {
    if constexpr (!WriteDetail) {
        if (y_border) {
            std::memset(w_row, 0, static_cast<size_t>(width) * sizeof(uint16_t));
            return;
        }
    }
    const __m256 vw0 = _mm256_set1_ps(w0);
    const __m256 vw1 = _mm256_set1_ps(w1);
    const __m256 vw2 = _mm256_set1_ps(w2);
    const __m256 vw3 = _mm256_set1_ps(w3);
    const __m256 vw4 = _mm256_set1_ps(w4);
    (void)point_one;
    const __m256 vfac = _mm256_set1_ps(factor);
    const __m256 vabs = _mm256_castsi256_ps(_mm256_set1_epi32(0x7fffffff));
    const __m256 v_wscale = _mm256_set1_ps(w_scale);
    const __m256 v_zero = _mm256_setzero_ps();
    const __m256 v_65535 = _mm256_set1_ps(65535.0f);

    const uint8_t* r8 = static_cast<const uint8_t*>(raw_row);
    const uint16_t* r16 = static_cast<const uint16_t*>(raw_row);

    int64_t x = 0;
    for (; x + 8 <= width; x += 8) {
        const int64_t off = x * 3;
        const __m256 lo0 = pyr_lo_avx2<Mode>(hr0, hr1, hr2, hr3, hr4, off, vw0, vw1, vw2, vw3, vw4, v_zero);
        const __m256 lo1 = pyr_lo_avx2<Mode>(hr0, hr1, hr2, hr3, hr4, off + 8, vw0, vw1, vw2, vw3, vw4, v_zero);
        const __m256 lo2 = pyr_lo_avx2<Mode>(hr0, hr1, hr2, hr3, hr4, off + 16, vw0, vw1, vw2, vw3, vw4, v_zero);

        const __m256 s0 = load_raw8_scaled_avx2<RawU8>(raw_row, off, vfac);
        const __m256 s1 = load_raw8_scaled_avx2<RawU8>(raw_row, off + 8, vfac);
        const __m256 s2 = load_raw8_scaled_avx2<RawU8>(raw_row, off + 16, vfac);

        const __m256 v0 = _mm256_sub_ps(s0, lo0);
        const __m256 v1 = _mm256_sub_ps(s1, lo1);
        const __m256 v2 = _mm256_sub_ps(s2, lo2);

        if constexpr (WriteDetail) {
            _mm256_storeu_ps(acc_row + off, v0);
            _mm256_storeu_ps(acc_row + off + 8, v1);
            _mm256_storeu_ps(acc_row + off + 16, v2);
        }
        if (!y_border && w_row != nullptr) {
            _mm_storeu_si128(reinterpret_cast<__m128i*>(w_row + x),
                             encode_weights8_from_rgb24_avx2(v0, v1, v2, vabs, v_wscale, v_zero, v_65535));
        }
    }
    for (; x < width; ++x) {
        const int64_t off3 = x * 3;
        const float lo0 = pyr_lo_scalar<Mode>(hr0, hr1, hr2, hr3, hr4, off3, w0, w1, w2, w3, w4);
        const float lo1 = pyr_lo_scalar<Mode>(hr0, hr1, hr2, hr3, hr4, off3 + 1, w0, w1, w2, w3, w4);
        const float lo2 = pyr_lo_scalar<Mode>(hr0, hr1, hr2, hr3, hr4, off3 + 2, w0, w1, w2, w3, w4);
        float s0, s1, s2;
        if constexpr (RawU8) {
            s0 = static_cast<float>(r8[off3]) * factor;
            s1 = static_cast<float>(r8[off3 + 1]) * factor;
            s2 = static_cast<float>(r8[off3 + 2]) * factor;
        } else {
            s0 = static_cast<float>(r16[off3]) * factor;
            s1 = static_cast<float>(r16[off3 + 1]) * factor;
            s2 = static_cast<float>(r16[off3 + 2]) * factor;
        }
        const float v0 = s0 - lo0;
        const float v1 = s1 - lo1;
        const float v2 = s2 - lo2;
        if constexpr (WriteDetail) {
            acc_row[off3] = v0;
            acc_row[off3 + 1] = v1;
            acc_row[off3 + 2] = v2;
        }
        if (!y_border && w_row != nullptr) {
            w_row[x] = encode_weight_scalar((std::abs(v0) + std::abs(v1)) + std::abs(v2), false, w_scale);
        }
    }
    if (w_row != nullptr) {
        if (y_border) {
            std::memset(w_row, 0, static_cast<size_t>(width) * sizeof(uint16_t));
        } else if (width > 2) {
            w_row[0] = 0;
            w_row[width - 1] = 0;
        }
    }
}

template <bool RawU8, bool WriteDetail>
void pyr_level0_from_raw_pair_impl_avx2(
    const float* hr0, const float* hr1, const float* hr2, const float* hr3, const float* hr4,
    const void* raw_even, const void* raw_odd,
    float* acc_even, float* acc_odd,
    uint16_t* w_even, uint16_t* w_odd, int64_t width,
    float factor, float e0, float e1, float e2, float e3, float point_one, float w_scale
) {
    const __m256 ve0 = _mm256_set1_ps(e0);
    const __m256 ve1 = _mm256_set1_ps(e1);
    const __m256 ve2 = _mm256_set1_ps(e2);
    const __m256 ve3 = _mm256_set1_ps(e3);
    (void)point_one;
    const __m256 vfac = _mm256_set1_ps(factor);
    const __m256 vabs = _mm256_castsi256_ps(_mm256_set1_epi32(0x7fffffff));
    const __m256 v_wscale = _mm256_set1_ps(w_scale);
    const __m256 v_zero = _mm256_setzero_ps();
    const __m256 v_65535 = _mm256_set1_ps(65535.0f);

    const uint8_t* r8_e = static_cast<const uint8_t*>(raw_even);
    const uint8_t* r8_o = static_cast<const uint8_t*>(raw_odd);
    const uint16_t* r16_e = static_cast<const uint16_t*>(raw_even);
    const uint16_t* r16_o = static_cast<const uint16_t*>(raw_odd);

    int64_t x = 0;
    for (; x + 8 <= width; x += 8) {
        const int64_t off = x * 3;
        __m256 le0, lo0, le1, lo1, le2, lo2;
        pyr_lo_pair_avx2(hr0, hr1, hr2, hr3, hr4, off, ve0, ve1, ve2, ve3, v_zero, le0, lo0);
        pyr_lo_pair_avx2(hr0, hr1, hr2, hr3, hr4, off + 8, ve0, ve1, ve2, ve3, v_zero, le1, lo1);
        pyr_lo_pair_avx2(hr0, hr1, hr2, hr3, hr4, off + 16, ve0, ve1, ve2, ve3, v_zero, le2, lo2);

        const __m256 se0 = load_raw8_scaled_avx2<RawU8>(raw_even, off, vfac);
        const __m256 se1 = load_raw8_scaled_avx2<RawU8>(raw_even, off + 8, vfac);
        const __m256 se2 = load_raw8_scaled_avx2<RawU8>(raw_even, off + 16, vfac);
        const __m256 ve_0 = _mm256_sub_ps(se0, le0);
        const __m256 ve_1 = _mm256_sub_ps(se1, le1);
        const __m256 ve_2 = _mm256_sub_ps(se2, le2);
        if constexpr (WriteDetail) {
            _mm256_storeu_ps(acc_even + off, ve_0);
            _mm256_storeu_ps(acc_even + off + 8, ve_1);
            _mm256_storeu_ps(acc_even + off + 16, ve_2);
        }
        if (w_even != nullptr) {
            _mm_storeu_si128(reinterpret_cast<__m128i*>(w_even + x),
                             encode_weights8_from_rgb24_avx2(ve_0, ve_1, ve_2, vabs, v_wscale, v_zero, v_65535));
        }

        const __m256 so0 = load_raw8_scaled_avx2<RawU8>(raw_odd, off, vfac);
        const __m256 so1 = load_raw8_scaled_avx2<RawU8>(raw_odd, off + 8, vfac);
        const __m256 so2 = load_raw8_scaled_avx2<RawU8>(raw_odd, off + 16, vfac);
        const __m256 vo_0 = _mm256_sub_ps(so0, lo0);
        const __m256 vo_1 = _mm256_sub_ps(so1, lo1);
        const __m256 vo_2 = _mm256_sub_ps(so2, lo2);
        if constexpr (WriteDetail) {
            _mm256_storeu_ps(acc_odd + off, vo_0);
            _mm256_storeu_ps(acc_odd + off + 8, vo_1);
            _mm256_storeu_ps(acc_odd + off + 16, vo_2);
        }
        if (w_odd != nullptr) {
            _mm_storeu_si128(reinterpret_cast<__m128i*>(w_odd + x),
                             encode_weights8_from_rgb24_avx2(vo_0, vo_1, vo_2, vabs, v_wscale, v_zero, v_65535));
        }
    }
    for (; x < width; ++x) {
        const int64_t off3 = x * 3;
        const float le0 = ((hr0[off3] * e0 + hr1[off3] * e1) + hr2[off3] * e2) + hr3[off3] * e3 + 0.0f;
        const float le1 = ((hr0[off3 + 1] * e0 + hr1[off3 + 1] * e1) + hr2[off3 + 1] * e2) + hr3[off3 + 1] * e3 + 0.0f;
        const float le2 = ((hr0[off3 + 2] * e0 + hr1[off3 + 2] * e1) + hr2[off3 + 2] * e2) + hr3[off3 + 2] * e3 + 0.0f;

        const float lo0 = ((0.0f + hr1[off3] * e3) + hr2[off3] * e2) + hr3[off3] * e1 + hr4[off3] * e0;
        const float lo1 = ((0.0f + hr1[off3 + 1] * e3) + hr2[off3 + 1] * e2) + hr3[off3 + 1] * e1 + hr4[off3 + 1] * e0;
        const float lo2 = ((0.0f + hr1[off3 + 2] * e3) + hr2[off3 + 2] * e2) + hr3[off3 + 2] * e1 + hr4[off3 + 2] * e0;

        float se0, se1, se2, so0, so1, so2;
        if constexpr (RawU8) {
            se0 = static_cast<float>(r8_e[off3]) * factor;
            se1 = static_cast<float>(r8_e[off3 + 1]) * factor;
            se2 = static_cast<float>(r8_e[off3 + 2]) * factor;
            so0 = static_cast<float>(r8_o[off3]) * factor;
            so1 = static_cast<float>(r8_o[off3 + 1]) * factor;
            so2 = static_cast<float>(r8_o[off3 + 2]) * factor;
        } else {
            se0 = static_cast<float>(r16_e[off3]) * factor;
            se1 = static_cast<float>(r16_e[off3 + 1]) * factor;
            se2 = static_cast<float>(r16_e[off3 + 2]) * factor;
            so0 = static_cast<float>(r16_o[off3]) * factor;
            so1 = static_cast<float>(r16_o[off3 + 1]) * factor;
            so2 = static_cast<float>(r16_o[off3 + 2]) * factor;
        }
        const float ve0_s = se0 - le0;
        const float ve1_s = se1 - le1;
        const float ve2_s = se2 - le2;
        if constexpr (WriteDetail) {
            acc_even[off3] = ve0_s;
            acc_even[off3 + 1] = ve1_s;
            acc_even[off3 + 2] = ve2_s;
        }
        if (w_even != nullptr) {
            w_even[x] = encode_weight_scalar((std::abs(ve0_s) + std::abs(ve1_s)) + std::abs(ve2_s), false, w_scale);
        }

        const float vo0_s = so0 - lo0;
        const float vo1_s = so1 - lo1;
        const float vo2_s = so2 - lo2;
        if constexpr (WriteDetail) {
            acc_odd[off3] = vo0_s;
            acc_odd[off3 + 1] = vo1_s;
            acc_odd[off3 + 2] = vo2_s;
        }
        if (w_odd != nullptr) {
            w_odd[x] = encode_weight_scalar((std::abs(vo0_s) + std::abs(vo1_s)) + std::abs(vo2_s), false, w_scale);
        }
    }
    if (width > 2) {
        if (w_even != nullptr) {
            w_even[0] = 0;
            w_even[width - 1] = 0;
        }
        if (w_odd != nullptr) {
            w_odd[0] = 0;
            w_odd[width - 1] = 0;
        }
    }
}

template <int Mode, bool RawU8>
void pyr_level0_unfiltered_merge_impl_avx2(
    const float* hr0, const float* hr1, const float* hr2, const float* hr3, const float* hr4,
    const void* raw_row, float* acc_row, uint16_t* best_row, uint16_t* win_row,
    int64_t width, float factor, uint16_t index, bool first,
    float w0, float w1, float w2, float w3, float w4, float point_one,
    float w_scale, bool y_border
) {
    if (first) {
        pyr_level0_from_raw_row_impl_avx2<Mode, RawU8, true>(
            hr0, hr1, hr2, hr3, hr4, raw_row, acc_row, best_row, width,
            factor, w0, w1, w2, w3, w4, point_one, w_scale, y_border);
        if (win_row != nullptr) {
            std::fill_n(win_row, width, index);
        }
        return;
    }
    if (y_border) {
        return;
    }
    const __m256 vw0 = _mm256_set1_ps(w0);
    const __m256 vw1 = _mm256_set1_ps(w1);
    const __m256 vw2 = _mm256_set1_ps(w2);
    const __m256 vw3 = _mm256_set1_ps(w3);
    const __m256 vw4 = _mm256_set1_ps(w4);
    (void)point_one;
    const __m256 vfac = _mm256_set1_ps(factor);
    const __m256 vabs = _mm256_castsi256_ps(_mm256_set1_epi32(0x7fffffff));
    const __m256 v_wscale = _mm256_set1_ps(w_scale);
    const __m256 v_zero = _mm256_setzero_ps();
    const __m256 v_65535 = _mm256_set1_ps(65535.0f);
    const __m128i v_ones = _mm_set1_epi32(-1);
    const __m128i v_idx = _mm_set1_epi16(static_cast<int16_t>(index));

    const uint8_t* r8 = static_cast<const uint8_t*>(raw_row);
    const uint16_t* r16 = static_cast<const uint16_t*>(raw_row);

    int64_t x = 0;
    for (; x + 8 <= width; x += 8) {
        const int64_t off = x * 3;
        const __m256 lo0 = pyr_lo_avx2<Mode>(hr0, hr1, hr2, hr3, hr4, off, vw0, vw1, vw2, vw3, vw4, v_zero);
        const __m256 lo1 = pyr_lo_avx2<Mode>(hr0, hr1, hr2, hr3, hr4, off + 8, vw0, vw1, vw2, vw3, vw4, v_zero);
        const __m256 lo2 = pyr_lo_avx2<Mode>(hr0, hr1, hr2, hr3, hr4, off + 16, vw0, vw1, vw2, vw3, vw4, v_zero);

        const __m256 s0 = load_raw8_scaled_avx2<RawU8>(raw_row, off, vfac);
        const __m256 s1 = load_raw8_scaled_avx2<RawU8>(raw_row, off + 8, vfac);
        const __m256 s2 = load_raw8_scaled_avx2<RawU8>(raw_row, off + 16, vfac);

        const __m256 v0 = _mm256_sub_ps(s0, lo0);
        const __m256 v1 = _mm256_sub_ps(s1, lo1);
        const __m256 v2 = _mm256_sub_ps(s2, lo2);

        __m128i w8 = encode_weights8_from_rgb24_avx2(v0, v1, v2, vabs, v_wscale, v_zero, v_65535);
        if (width > 2) {
            if (x == 0) {
                w8 = _mm_insert_epi16(w8, 0, 0);
            }
            if (x + 8 == width) {
                w8 = _mm_insert_epi16(w8, 0, 7);
            }
        }
        const __m128i b8 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(best_row + x));
        const __m128i mx8 = _mm_max_epu16(w8, b8);
        const __m128i le8 = _mm_cmpeq_epi16(mx8, b8);
        if (_mm_testc_si128(le8, v_ones)) {
            continue;
        }
        _mm_storeu_si128(reinterpret_cast<__m128i*>(best_row + x), mx8);
        if (win_row != nullptr) {
            const __m128i prev_w = _mm_loadu_si128(reinterpret_cast<const __m128i*>(win_row + x));
            _mm_storeu_si128(reinterpret_cast<__m128i*>(win_row + x),
                             _mm_blendv_epi8(prev_w, v_idx, _mm_andnot_si128(le8, v_ones)));
        }
        if (_mm_testz_si128(le8, le8)) {
            _mm256_storeu_ps(acc_row + off, v0);
            _mm256_storeu_ps(acc_row + off + 8, v1);
            _mm256_storeu_ps(acc_row + off + 16, v2);
        } else {
            __m256 m0, m1, m2;
            expand_win8_to_rgb24_masks_avx2(le8, m0, m1, m2);
            _mm256_storeu_ps(acc_row + off, _mm256_blendv_ps(_mm256_loadu_ps(acc_row + off), v0, m0));
            _mm256_storeu_ps(acc_row + off + 8, _mm256_blendv_ps(_mm256_loadu_ps(acc_row + off + 8), v1, m1));
            _mm256_storeu_ps(acc_row + off + 16, _mm256_blendv_ps(_mm256_loadu_ps(acc_row + off + 16), v2, m2));
        }
    }
    for (; x < width; ++x) {
        const bool x_border = (width > 2) && (x == 0 || x == width - 1);
        if (x_border) {
            continue;
        }
        const int64_t off3 = x * 3;
        const float lo0 = pyr_lo_scalar<Mode>(hr0, hr1, hr2, hr3, hr4, off3, w0, w1, w2, w3, w4);
        const float lo1 = pyr_lo_scalar<Mode>(hr0, hr1, hr2, hr3, hr4, off3 + 1, w0, w1, w2, w3, w4);
        const float lo2 = pyr_lo_scalar<Mode>(hr0, hr1, hr2, hr3, hr4, off3 + 2, w0, w1, w2, w3, w4);
        float s0, s1, s2;
        if constexpr (RawU8) {
            s0 = static_cast<float>(r8[off3]) * factor;
            s1 = static_cast<float>(r8[off3 + 1]) * factor;
            s2 = static_cast<float>(r8[off3 + 2]) * factor;
        } else {
            s0 = static_cast<float>(r16[off3]) * factor;
            s1 = static_cast<float>(r16[off3 + 1]) * factor;
            s2 = static_cast<float>(r16[off3 + 2]) * factor;
        }
        const float v0 = s0 - lo0;
        const float v1 = s1 - lo1;
        const float v2 = s2 - lo2;
        const uint16_t wval = encode_weight_scalar((std::abs(v0) + std::abs(v1)) + std::abs(v2), false, w_scale);
        if (wval > best_row[x]) {
            best_row[x] = wval;
            if (win_row != nullptr) {
                win_row[x] = index;
            }
            acc_row[off3] = v0;
            acc_row[off3 + 1] = v1;
            acc_row[off3 + 2] = v2;
        }
    }
}

}

void pyr_level0_weights_3c_f32_from_raw_avx2(
    const float* hr0, const float* hr1, const float* hr2, const float* hr3, const float* hr4,
    const void* raw_row, bool raw_is_u8, uint16_t* w_row, int64_t width,
    float factor, float w0, float w1, float w2, float w3, float w4, float point_one,
    float w_scale, bool y_border
) {
    if (raw_is_u8) {
        if (w4 == 0.0f) pyr_level0_from_raw_row_impl_avx2<0, true, false>(hr0, hr1, hr2, hr3, hr4, raw_row, nullptr, w_row, width, factor, w0, w1, w2, w3, w4, point_one, w_scale, y_border);
        else if (w0 == 0.0f) pyr_level0_from_raw_row_impl_avx2<1, true, false>(hr0, hr1, hr2, hr3, hr4, raw_row, nullptr, w_row, width, factor, w0, w1, w2, w3, w4, point_one, w_scale, y_border);
        else pyr_level0_from_raw_row_impl_avx2<2, true, false>(hr0, hr1, hr2, hr3, hr4, raw_row, nullptr, w_row, width, factor, w0, w1, w2, w3, w4, point_one, w_scale, y_border);
    } else {
        if (w4 == 0.0f) pyr_level0_from_raw_row_impl_avx2<0, false, false>(hr0, hr1, hr2, hr3, hr4, raw_row, nullptr, w_row, width, factor, w0, w1, w2, w3, w4, point_one, w_scale, y_border);
        else if (w0 == 0.0f) pyr_level0_from_raw_row_impl_avx2<1, false, false>(hr0, hr1, hr2, hr3, hr4, raw_row, nullptr, w_row, width, factor, w0, w1, w2, w3, w4, point_one, w_scale, y_border);
        else pyr_level0_from_raw_row_impl_avx2<2, false, false>(hr0, hr1, hr2, hr3, hr4, raw_row, nullptr, w_row, width, factor, w0, w1, w2, w3, w4, point_one, w_scale, y_border);
    }
}

void pyr_level0_weights_3c_pair_from_raw_avx2(
    const float* hr0, const float* hr1, const float* hr2, const float* hr3, const float* hr4,
    const void* raw_even, const void* raw_odd, bool raw_is_u8,
    uint16_t* w_even, uint16_t* w_odd, int64_t width,
    float factor, float e0, float e1, float e2, float e3, float point_one, float w_scale
) {
    if (raw_is_u8) {
        pyr_level0_from_raw_pair_impl_avx2<true, false>(
            hr0, hr1, hr2, hr3, hr4, raw_even, raw_odd, nullptr, nullptr, w_even, w_odd, width, factor, e0, e1, e2, e3, point_one, w_scale);
    } else {
        pyr_level0_from_raw_pair_impl_avx2<false, false>(
            hr0, hr1, hr2, hr3, hr4, raw_even, raw_odd, nullptr, nullptr, w_even, w_odd, width, factor, e0, e1, e2, e3, point_one, w_scale);
    }
}

void pyr_level0_first_3c_from_raw_avx2(
    const float* hr0, const float* hr1, const float* hr2, const float* hr3, const float* hr4,
    const void* raw_row, bool raw_is_u8, float* acc_row, uint16_t* best_row, int64_t width,
    float factor, float w0, float w1, float w2, float w3, float w4, float point_one,
    float w_scale, bool y_border
) {
    if (raw_is_u8) {
        if (w4 == 0.0f) pyr_level0_from_raw_row_impl_avx2<0, true, true>(hr0, hr1, hr2, hr3, hr4, raw_row, acc_row, best_row, width, factor, w0, w1, w2, w3, w4, point_one, w_scale, y_border);
        else if (w0 == 0.0f) pyr_level0_from_raw_row_impl_avx2<1, true, true>(hr0, hr1, hr2, hr3, hr4, raw_row, acc_row, best_row, width, factor, w0, w1, w2, w3, w4, point_one, w_scale, y_border);
        else pyr_level0_from_raw_row_impl_avx2<2, true, true>(hr0, hr1, hr2, hr3, hr4, raw_row, acc_row, best_row, width, factor, w0, w1, w2, w3, w4, point_one, w_scale, y_border);
    } else {
        if (w4 == 0.0f) pyr_level0_from_raw_row_impl_avx2<0, false, true>(hr0, hr1, hr2, hr3, hr4, raw_row, acc_row, best_row, width, factor, w0, w1, w2, w3, w4, point_one, w_scale, y_border);
        else if (w0 == 0.0f) pyr_level0_from_raw_row_impl_avx2<1, false, true>(hr0, hr1, hr2, hr3, hr4, raw_row, acc_row, best_row, width, factor, w0, w1, w2, w3, w4, point_one, w_scale, y_border);
        else pyr_level0_from_raw_row_impl_avx2<2, false, true>(hr0, hr1, hr2, hr3, hr4, raw_row, acc_row, best_row, width, factor, w0, w1, w2, w3, w4, point_one, w_scale, y_border);
    }
}

void pyr_level0_first_3c_pair_from_raw_avx2(
    const float* hr0, const float* hr1, const float* hr2, const float* hr3, const float* hr4,
    const void* raw_even, const void* raw_odd, bool raw_is_u8,
    float* acc_even, float* acc_odd,
    uint16_t* best_even, uint16_t* best_odd, int64_t width,
    float factor, float e0, float e1, float e2, float e3, float point_one, float w_scale
) {
    if (raw_is_u8) {
        pyr_level0_from_raw_pair_impl_avx2<true, true>(
            hr0, hr1, hr2, hr3, hr4, raw_even, raw_odd, acc_even, acc_odd, best_even, best_odd, width, factor, e0, e1, e2, e3, point_one, w_scale);
    } else {
        pyr_level0_from_raw_pair_impl_avx2<false, true>(
            hr0, hr1, hr2, hr3, hr4, raw_even, raw_odd, acc_even, acc_odd, best_even, best_odd, width, factor, e0, e1, e2, e3, point_one, w_scale);
    }
}

void pyr_level0_unfiltered_merge_3c_from_raw_avx2(
    const float* hr0, const float* hr1, const float* hr2, const float* hr3, const float* hr4,
    const void* raw_row, bool raw_is_u8, float* acc_row, uint16_t* best_row, uint16_t* win_row,
    int64_t width, float factor, uint16_t index, bool first,
    float w0, float w1, float w2, float w3, float w4, float point_one,
    float w_scale, bool y_border
) {
    if (raw_is_u8) {
        if (w4 == 0.0f) pyr_level0_unfiltered_merge_impl_avx2<0, true>(hr0, hr1, hr2, hr3, hr4, raw_row, acc_row, best_row, win_row, width, factor, index, first, w0, w1, w2, w3, w4, point_one, w_scale, y_border);
        else if (w0 == 0.0f) pyr_level0_unfiltered_merge_impl_avx2<1, true>(hr0, hr1, hr2, hr3, hr4, raw_row, acc_row, best_row, win_row, width, factor, index, first, w0, w1, w2, w3, w4, point_one, w_scale, y_border);
        else pyr_level0_unfiltered_merge_impl_avx2<2, true>(hr0, hr1, hr2, hr3, hr4, raw_row, acc_row, best_row, win_row, width, factor, index, first, w0, w1, w2, w3, w4, point_one, w_scale, y_border);
    } else {
        if (w4 == 0.0f) pyr_level0_unfiltered_merge_impl_avx2<0, false>(hr0, hr1, hr2, hr3, hr4, raw_row, acc_row, best_row, win_row, width, factor, index, first, w0, w1, w2, w3, w4, point_one, w_scale, y_border);
        else if (w0 == 0.0f) pyr_level0_unfiltered_merge_impl_avx2<1, false>(hr0, hr1, hr2, hr3, hr4, raw_row, acc_row, best_row, win_row, width, factor, index, first, w0, w1, w2, w3, w4, point_one, w_scale, y_border);
        else pyr_level0_unfiltered_merge_impl_avx2<2, false>(hr0, hr1, hr2, hr3, hr4, raw_row, acc_row, best_row, win_row, width, factor, index, first, w0, w1, w2, w3, w4, point_one, w_scale, y_border);
    }
}

bool pyr_any_gt_u16_avx2(const uint16_t* wr, const uint16_t* br, int64_t width) {
    const __m256i v_ones = _mm256_set1_epi32(-1);
    int64_t x = 0;
    for (; x + 16 <= width; x += 16) {
        const __m256i wv = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(wr + x));
        const __m256i bv = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(br + x));
        const __m256i mx = _mm256_max_epu16(wv, bv);
        const __m256i le = _mm256_cmpeq_epi16(mx, bv);
        if (!_mm256_testc_si256(le, v_ones)) {
            return true;
        }
    }
    for (; x < width; ++x) {
        if (wr[x] > br[x]) {
            return true;
        }
    }
    return false;
}

namespace {

inline int ctz32_nonzero(uint32_t v) {
#if defined(_MSC_VER)
    unsigned long idx = 0;
    _BitScanForward(&idx, v);
    return static_cast<int>(idx);
#else
    return __builtin_ctz(v);
#endif
}

template <int Mode, bool RawU8>
void pyr_level0_merge_span_impl_avx2(
    const uint16_t* wr, uint16_t* br, uint16_t* win_row,
    const float* hr0, const float* hr1, const float* hr2, const float* hr3, const float* hr4,
    const void* raw_row, float* acc_row,
    int64_t x_start, int64_t x_stop, float factor, uint16_t index, bool first,
    float w0, float w1, float w2, float w3, float w4, float point_one
) {
    const uint8_t* s8 = static_cast<const uint8_t*>(raw_row);
    const uint16_t* s16 = static_cast<const uint16_t*>(raw_row);
    const __m256 vw0 = _mm256_set1_ps(w0);
    const __m256 vw1 = _mm256_set1_ps(w1);
    const __m256 vw2 = _mm256_set1_ps(w2);
    const __m256 vw3 = _mm256_set1_ps(w3);
    const __m256 vw4 = _mm256_set1_ps(w4);
    (void)point_one;
    const __m256 vfac = _mm256_set1_ps(factor);
    const __m256 vzero = _mm256_setzero_ps();

    if (first) {
        const int64_t span_w = x_stop - x_start;
        if (span_w <= 0) {
            return;
        }
        std::memmove(br + x_start, wr + x_start, static_cast<size_t>(span_w) * sizeof(uint16_t));
        if (win_row != nullptr) {
            std::fill_n(win_row + x_start, span_w, index);
        }
        const int64_t b_end = x_stop * 3;
        int64_t b = x_start * 3;
        for (; b + 8 <= b_end; b += 8) {
            const __m256 lo = pyr_lo_avx2<Mode>(hr0, hr1, hr2, hr3, hr4, b, vw0, vw1, vw2, vw3, vw4, vzero);
            const __m256 s = load_raw8_scaled_avx2<RawU8>(raw_row, b, vfac);
            _mm256_storeu_ps(acc_row + b, _mm256_sub_ps(s, lo));
        }
        for (; b < b_end; ++b) {
            const float lo = pyr_lo_scalar<Mode>(hr0, hr1, hr2, hr3, hr4, b, w0, w1, w2, w3, w4);
            const float s = (RawU8 ? static_cast<float>(s8[b]) : static_cast<float>(s16[b])) * factor;
            acc_row[b] = s - lo;
        }
        return;
    }

    const __m256i v_ones256 = _mm256_set1_epi32(-1);
    const __m128i v_ones128 = _mm_set1_epi32(-1);
    const __m128i v_idx128 = _mm_set1_epi16(static_cast<int16_t>(index));

    int64_t x = x_start;
    while (x + 8 <= x_stop) {
        if (x + 16 <= x_stop) {
            const __m256i wv16 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(wr + x));
            const __m256i bv16 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(br + x));
            if (_mm256_testc_si256(_mm256_cmpeq_epi16(_mm256_max_epu16(wv16, bv16), bv16), v_ones256)) {
                x += 16;
                continue;
            }
        }
        const __m128i w8 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(wr + x));
        const __m128i b8 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(br + x));
        const __m128i mx8 = _mm_max_epu16(w8, b8);
        const __m128i le8 = _mm_cmpeq_epi16(mx8, b8);
        if (_mm_testc_si128(le8, v_ones128)) {
            x += 8;
            continue;
        }
        if (_mm_testz_si128(le8, le8)) {
            _mm_storeu_si128(reinterpret_cast<__m128i*>(br + x), w8);
            if (win_row != nullptr) {
                _mm_storeu_si128(reinterpret_cast<__m128i*>(win_row + x), v_idx128);
            }
            const int64_t off = x * 3;
            const __m256 lo0 = pyr_lo_avx2<Mode>(hr0, hr1, hr2, hr3, hr4, off, vw0, vw1, vw2, vw3, vw4, vzero);
            const __m256 lo1 = pyr_lo_avx2<Mode>(hr0, hr1, hr2, hr3, hr4, off + 8, vw0, vw1, vw2, vw3, vw4, vzero);
            const __m256 lo2 = pyr_lo_avx2<Mode>(hr0, hr1, hr2, hr3, hr4, off + 16, vw0, vw1, vw2, vw3, vw4, vzero);
            const __m256 sv0 = load_raw8_scaled_avx2<RawU8>(raw_row, off, vfac);
            const __m256 sv1 = load_raw8_scaled_avx2<RawU8>(raw_row, off + 8, vfac);
            const __m256 sv2 = load_raw8_scaled_avx2<RawU8>(raw_row, off + 16, vfac);
            _mm256_storeu_ps(acc_row + off, _mm256_sub_ps(sv0, lo0));
            _mm256_storeu_ps(acc_row + off + 8, _mm256_sub_ps(sv1, lo1));
            _mm256_storeu_ps(acc_row + off + 16, _mm256_sub_ps(sv2, lo2));
            x += 8;
            continue;
        }
        const uint32_t win_bits = static_cast<uint32_t>(~_mm_movemask_epi8(le8)) & 0x5555u;
        if ((win_bits & (win_bits - 1u)) != 0u) {
            _mm_storeu_si128(reinterpret_cast<__m128i*>(br + x), mx8);
            if (win_row != nullptr) {
                const __m128i prev_w = _mm_loadu_si128(reinterpret_cast<const __m128i*>(win_row + x));
                _mm_storeu_si128(reinterpret_cast<__m128i*>(win_row + x),
                                 _mm_blendv_epi8(prev_w, v_idx128, _mm_andnot_si128(le8, v_ones128)));
            }
            const int64_t off = x * 3;
            const __m256 lo0 = pyr_lo_avx2<Mode>(hr0, hr1, hr2, hr3, hr4, off, vw0, vw1, vw2, vw3, vw4, vzero);
            const __m256 lo1 = pyr_lo_avx2<Mode>(hr0, hr1, hr2, hr3, hr4, off + 8, vw0, vw1, vw2, vw3, vw4, vzero);
            const __m256 lo2 = pyr_lo_avx2<Mode>(hr0, hr1, hr2, hr3, hr4, off + 16, vw0, vw1, vw2, vw3, vw4, vzero);
            const __m256 sv0 = load_raw8_scaled_avx2<RawU8>(raw_row, off, vfac);
            const __m256 sv1 = load_raw8_scaled_avx2<RawU8>(raw_row, off + 8, vfac);
            const __m256 sv2 = load_raw8_scaled_avx2<RawU8>(raw_row, off + 16, vfac);
            const __m256 v0 = _mm256_sub_ps(sv0, lo0);
            const __m256 v1 = _mm256_sub_ps(sv1, lo1);
            const __m256 v2 = _mm256_sub_ps(sv2, lo2);
            __m256 m0, m1, m2;
            expand_win8_to_rgb24_masks_avx2(le8, m0, m1, m2);
            _mm256_storeu_ps(acc_row + off, _mm256_blendv_ps(_mm256_loadu_ps(acc_row + off), v0, m0));
            _mm256_storeu_ps(acc_row + off + 8, _mm256_blendv_ps(_mm256_loadu_ps(acc_row + off + 8), v1, m1));
            _mm256_storeu_ps(acc_row + off + 16, _mm256_blendv_ps(_mm256_loadu_ps(acc_row + off + 16), v2, m2));
            x += 8;
            continue;
        }
        const int64_t px = x + (ctz32_nonzero(win_bits) >> 1);
        br[px] = wr[px];
        if (win_row != nullptr) {
            win_row[px] = index;
        }
        const int64_t off3 = px * 3;
        const float lo0 = pyr_lo_scalar<Mode>(hr0, hr1, hr2, hr3, hr4, off3, w0, w1, w2, w3, w4);
        const float lo1 = pyr_lo_scalar<Mode>(hr0, hr1, hr2, hr3, hr4, off3 + 1, w0, w1, w2, w3, w4);
        const float lo2 = pyr_lo_scalar<Mode>(hr0, hr1, hr2, hr3, hr4, off3 + 2, w0, w1, w2, w3, w4);
        float s0, s1, s2;
        if constexpr (RawU8) {
            s0 = static_cast<float>(s8[off3]) * factor;
            s1 = static_cast<float>(s8[off3 + 1]) * factor;
            s2 = static_cast<float>(s8[off3 + 2]) * factor;
        } else {
            s0 = static_cast<float>(s16[off3]) * factor;
            s1 = static_cast<float>(s16[off3 + 1]) * factor;
            s2 = static_cast<float>(s16[off3 + 2]) * factor;
        }
        acc_row[off3] = s0 - lo0;
        acc_row[off3 + 1] = s1 - lo1;
        acc_row[off3 + 2] = s2 - lo2;
        x += 8;
    }

    for (; x < x_stop; ++x) {
        const uint16_t wval = wr[x];
        if (wval <= br[x]) {
            continue;
        }
        br[x] = wval;
        if (win_row != nullptr) {
            win_row[x] = index;
        }
        const int64_t off3 = x * 3;
        const float lo0 = pyr_lo_scalar<Mode>(hr0, hr1, hr2, hr3, hr4, off3, w0, w1, w2, w3, w4);
        const float lo1 = pyr_lo_scalar<Mode>(hr0, hr1, hr2, hr3, hr4, off3 + 1, w0, w1, w2, w3, w4);
        const float lo2 = pyr_lo_scalar<Mode>(hr0, hr1, hr2, hr3, hr4, off3 + 2, w0, w1, w2, w3, w4);
        float s0, s1, s2;
        if constexpr (RawU8) {
            s0 = static_cast<float>(s8[off3]) * factor;
            s1 = static_cast<float>(s8[off3 + 1]) * factor;
            s2 = static_cast<float>(s8[off3 + 2]) * factor;
        } else {
            s0 = static_cast<float>(s16[off3]) * factor;
            s1 = static_cast<float>(s16[off3 + 1]) * factor;
            s2 = static_cast<float>(s16[off3 + 2]) * factor;
        }
        acc_row[off3] = s0 - lo0;
        acc_row[off3 + 1] = s1 - lo1;
        acc_row[off3 + 2] = s2 - lo2;
    }
}

}

void pyr_level0_merge_3c_span_avx2(
    const uint16_t* wr, uint16_t* br, uint16_t* win_row,
    const float* hr0, const float* hr1, const float* hr2, const float* hr3, const float* hr4,
    const void* raw_row, bool raw_is_u8, float* acc_row,
    int64_t x_start, int64_t x_stop, float factor, uint16_t index, bool first,
    float w0, float w1, float w2, float w3, float w4, float point_one
) {
    if (raw_is_u8) {
        if (w4 == 0.0f) pyr_level0_merge_span_impl_avx2<0, true>(wr, br, win_row, hr0, hr1, hr2, hr3, hr4, raw_row, acc_row, x_start, x_stop, factor, index, first, w0, w1, w2, w3, w4, point_one);
        else if (w0 == 0.0f) pyr_level0_merge_span_impl_avx2<1, true>(wr, br, win_row, hr0, hr1, hr2, hr3, hr4, raw_row, acc_row, x_start, x_stop, factor, index, first, w0, w1, w2, w3, w4, point_one);
        else pyr_level0_merge_span_impl_avx2<2, true>(wr, br, win_row, hr0, hr1, hr2, hr3, hr4, raw_row, acc_row, x_start, x_stop, factor, index, first, w0, w1, w2, w3, w4, point_one);
    } else {
        if (w4 == 0.0f) pyr_level0_merge_span_impl_avx2<0, false>(wr, br, win_row, hr0, hr1, hr2, hr3, hr4, raw_row, acc_row, x_start, x_stop, factor, index, first, w0, w1, w2, w3, w4, point_one);
        else if (w0 == 0.0f) pyr_level0_merge_span_impl_avx2<1, false>(wr, br, win_row, hr0, hr1, hr2, hr3, hr4, raw_row, acc_row, x_start, x_stop, factor, index, first, w0, w1, w2, w3, w4, point_one);
        else pyr_level0_merge_span_impl_avx2<2, false>(wr, br, win_row, hr0, hr1, hr2, hr3, hr4, raw_row, acc_row, x_start, x_stop, factor, index, first, w0, w1, w2, w3, w4, point_one);
    }
}

void pyr_level0_merge_3c_row_avx2(
    const uint16_t* wr, uint16_t* br, uint16_t* win_row,
    const float* hr0, const float* hr1, const float* hr2, const float* hr3, const float* hr4,
    const void* raw_row, bool raw_is_u8, float* acc_row,
    int64_t width, float factor, uint16_t index, bool first,
    float w0, float w1, float w2, float w3, float w4, float point_one
) {
    pyr_level0_merge_3c_span_avx2(
        wr, br, win_row, hr0, hr1, hr2, hr3, hr4, raw_row, raw_is_u8,
        acc_row, 0, width, factor, index, first, w0, w1, w2, w3, w4, point_one);
}

void pyr_merge_f32_3c_row_avx2(
    const uint16_t* wr, uint16_t* br, uint16_t* win_row,
    const float* dr, float* ar, int64_t width, uint16_t index
) {
    const __m256i v_ones = _mm256_set1_epi32(-1);
    const __m128i v_ones128 = _mm_set1_epi32(-1);
    const __m256i v_idx = _mm256_set1_epi16(static_cast<int16_t>(index));
    int64_t x = 0;
    for (; x + 16 <= width; x += 16) {
        const __m256i wv = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(wr + x));
        const __m256i bv = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(br + x));
        const __m256i mx = _mm256_max_epu16(wv, bv);
        const __m256i le = _mm256_cmpeq_epi16(mx, bv);
        if (_mm256_testc_si256(le, v_ones)) {
            continue;
        }
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(br + x), mx);
        if (_mm256_testz_si256(le, le)) {
            if (win_row != nullptr) {
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(win_row + x), v_idx);
            }
            const int64_t off = x * 3;
            for (int blk = 0; blk < 6; ++blk) {
                _mm256_storeu_ps(ar + off + blk * 8, _mm256_loadu_ps(dr + off + blk * 8));
            }
            continue;
        }
        if (win_row != nullptr) {
            const __m256i prev_w = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(win_row + x));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(win_row + x),
                                 _mm256_blendv_epi8(prev_w, v_idx, _mm256_andnot_si256(le, v_ones)));
        }
        const __m128i lo8 = _mm256_castsi256_si128(le);
        if (!_mm_testc_si128(lo8, v_ones128)) {
            const int64_t off0 = x * 3;
            __m256 m0, m1, m2;
            expand_win8_to_rgb24_masks_avx2(lo8, m0, m1, m2);
            _mm256_storeu_ps(ar + off0, _mm256_blendv_ps(_mm256_loadu_ps(ar + off0), _mm256_loadu_ps(dr + off0), m0));
            _mm256_storeu_ps(ar + off0 + 8, _mm256_blendv_ps(_mm256_loadu_ps(ar + off0 + 8), _mm256_loadu_ps(dr + off0 + 8), m1));
            _mm256_storeu_ps(ar + off0 + 16, _mm256_blendv_ps(_mm256_loadu_ps(ar + off0 + 16), _mm256_loadu_ps(dr + off0 + 16), m2));
        }
        const __m128i hi8 = _mm256_extracti128_si256(le, 1);
        if (!_mm_testc_si128(hi8, v_ones128)) {
            const int64_t off1 = (x + 8) * 3;
            __m256 m0, m1, m2;
            expand_win8_to_rgb24_masks_avx2(hi8, m0, m1, m2);
            _mm256_storeu_ps(ar + off1, _mm256_blendv_ps(_mm256_loadu_ps(ar + off1), _mm256_loadu_ps(dr + off1), m0));
            _mm256_storeu_ps(ar + off1 + 8, _mm256_blendv_ps(_mm256_loadu_ps(ar + off1 + 8), _mm256_loadu_ps(dr + off1 + 8), m1));
            _mm256_storeu_ps(ar + off1 + 16, _mm256_blendv_ps(_mm256_loadu_ps(ar + off1 + 16), _mm256_loadu_ps(dr + off1 + 16), m2));
        }
    }
    for (; x < width; ++x) {
        const uint16_t wval = wr[x];
        if (wval > br[x]) {
            br[x] = wval;
            if (win_row != nullptr) {
                win_row[x] = index;
            }
            const int64_t off = x * 3;
            ar[off] = dr[off];
            ar[off + 1] = dr[off + 1];
            ar[off + 2] = dr[off + 2];
        }
    }
}

void pyr_output_f32_to_u8_row_avx2(const float* sr, uint8_t* dr, int64_t elems) {
    const __m256 v_zero = _mm256_setzero_ps();
    const __m256 v_one = _mm256_set1_ps(1.0f);
    const __m256 v_65535 = _mm256_set1_ps(65535.0f);
    int64_t i = 0;
    for (; i + 8 <= elems; i += 8) {
        __m256 v = _mm256_loadu_ps(sr + i);
        v = _mm256_blendv_ps(v, v_zero, _mm256_cmp_ps(v, v_zero, _CMP_LT_OQ));
        v = _mm256_blendv_ps(v, v_one, _mm256_cmp_ps(v, v_one, _CMP_GT_OQ));
        const __m256i q = _mm256_srli_epi32(_mm256_cvttps_epi32(_mm256_mul_ps(v, v_65535)), 8);
        const __m256i p16 = _mm256_permute4x64_epi64(_mm256_packs_epi32(q, q), 0xD8);
        const __m128i p8 = _mm_packus_epi16(_mm256_castsi256_si128(p16), _mm256_castsi256_si128(p16));
        _mm_storel_epi64(reinterpret_cast<__m128i*>(dr + i), p8);
    }
    for (; i < elems; ++i) {
        const float v = sr[i] < 0.0f ? 0.0f : (sr[i] > 1.0f ? 1.0f : sr[i]);
        dr[i] = static_cast<uint8_t>(static_cast<int32_t>(v * 65535.0f) >> 8);
    }
}

void pyr_output_f32_to_f32_row_avx2(const float* sr, float* dr, int64_t elems) {
    constexpr float kInv257 = static_cast<float>(1.0 / 257.0);
    const __m256 v_zero = _mm256_setzero_ps();
    const __m256 v_one = _mm256_set1_ps(1.0f);
    const __m256 v_65535 = _mm256_set1_ps(65535.0f);
    const __m256 v_inv257 = _mm256_set1_ps(kInv257);
    int64_t i = 0;
    for (; i + 8 <= elems; i += 8) {
        __m256 v = _mm256_loadu_ps(sr + i);
        v = _mm256_blendv_ps(v, v_zero, _mm256_cmp_ps(v, v_zero, _CMP_LT_OQ));
        v = _mm256_blendv_ps(v, v_one, _mm256_cmp_ps(v, v_one, _CMP_GT_OQ));
        const __m256 rounded = _mm256_round_ps(_mm256_mul_ps(v, v_65535),
            _MM_FROUND_CUR_DIRECTION | _MM_FROUND_NO_EXC);
        _mm256_storeu_ps(dr + i, _mm256_mul_ps(rounded, v_inv257));
    }
    for (; i < elems; ++i) {
        const float v = sr[i] < 0.0f ? 0.0f : (sr[i] > 1.0f ? 1.0f : sr[i]);
        dr[i] = std::nearbyintf(v * 65535.0f) * kInv257;
    }
}

void pyr_up_horiz_1c_row_avx2(
    const float* sr, float* dr, int64_t ix_start, int64_t pair_stop,
    float e0, float e1, float e2, float e3
) {
    const __m256 ve0 = _mm256_set1_ps(e0);
    const __m256 ve1 = _mm256_set1_ps(e1);
    const __m256 ve2 = _mm256_set1_ps(e2);
    const __m256 ve3 = _mm256_set1_ps(e3);
    int64_t x = ix_start;
    for (; x + 16 <= pair_stop; x += 16) {
        const int64_t left = x / 2 - 2;
        const float* p = sr + left;
        const __m256 s0 = _mm256_loadu_ps(p);
        const __m256 s1 = _mm256_loadu_ps(p + 1);
        const __m256 s2 = _mm256_loadu_ps(p + 2);
        const __m256 s3 = _mm256_loadu_ps(p + 3);
        const __m256 s4 = _mm256_loadu_ps(p + 4);
        const __m256 ve = _mm256_add_ps(
            _mm256_add_ps(_mm256_add_ps(_mm256_mul_ps(s0, ve0), _mm256_mul_ps(s1, ve1)),
                          _mm256_mul_ps(s2, ve2)),
            _mm256_mul_ps(s3, ve3));
        const __m256 vo = _mm256_add_ps(
            _mm256_add_ps(_mm256_add_ps(_mm256_mul_ps(s1, ve3), _mm256_mul_ps(s2, ve2)),
                          _mm256_mul_ps(s3, ve1)),
            _mm256_mul_ps(s4, ve0));
        const __m256 lo = _mm256_unpacklo_ps(ve, vo);
        const __m256 hi = _mm256_unpackhi_ps(ve, vo);
        _mm256_storeu_ps(dr + x, _mm256_permute2f128_ps(lo, hi, 0x20));
        _mm256_storeu_ps(dr + x + 8, _mm256_permute2f128_ps(lo, hi, 0x31));
    }
    for (; x < pair_stop; x += 2) {
        const int64_t left = x / 2 - 2;
        const float* p = sr + left;
        const float ve = (p[0] * e0 + p[1] * e1) + p[2] * e2;
        dr[x] = ve + p[3] * e3;
        const float vo = p[1] * e3 + p[2] * e2;
        dr[x + 1] = (vo + p[3] * e1) + p[4] * e0;
    }
}

void pyr_up_horiz_3c_row_avx2(
    const float* sr, float* dr, int64_t ix_start, int64_t pair_stop,
    float e0, float e1, float e2, float e3
) {
    const int64_t safe_stop = (pair_stop > ix_start) ? (pair_stop - 2) : ix_start;
    const __m256 vw_a = _mm256_set_m128(_mm_set1_ps(e3), _mm_set1_ps(e0));
    const __m256 vw_b = _mm256_set_m128(_mm_set1_ps(e2), _mm_set1_ps(e1));
    const __m256 vw_c = _mm256_set_m128(_mm_set1_ps(e1), _mm_set1_ps(e2));
    const __m256 vw_d = _mm256_set_m128(_mm_set1_ps(e0), _mm_set1_ps(e3));
    const __m256 zero = _mm256_setzero_ps();
    int64_t x = ix_start;
    if (x < safe_stop) {
        const float* p = sr + (x / 2 - 2) * 3;
        __m128 a = _mm_loadu_ps(p);
        __m128 b = _mm_loadu_ps(p + 3);
        __m128 c = _mm_loadu_ps(p + 6);
        __m128 d = _mm_loadu_ps(p + 9);
        for (; x < safe_stop; x += 2) {
            p = sr + (x / 2 - 2) * 3;
            const __m128 e = _mm_loadu_ps(p + 12);
            const __m256 p0 = _mm256_set_m128(b, a);
            const __m256 p1 = _mm256_set_m128(c, b);
            const __m256 p2 = _mm256_set_m128(d, c);
            const __m256 p3 = _mm256_set_m128(e, d);
            const __m256 first = _mm256_mul_ps(p0, vw_a);
            __m256 v = _mm256_add_ps(
                _mm256_add_ps(_mm256_blend_ps(first, _mm256_add_ps(zero, first), 0xF0),
                              _mm256_mul_ps(p1, vw_b)),
                _mm256_mul_ps(p2, vw_c));
            v = _mm256_add_ps(v, _mm256_mul_ps(p3, vw_d));
            v = _mm256_blend_ps(v, _mm256_add_ps(v, zero), 0x0F);
            float* d0 = dr + x * 3;
            _mm_storeu_ps(d0, _mm256_castps256_ps128(v));
            _mm_storeu_ps(d0 + 3, _mm256_extractf128_ps(v, 1));
            a = b; b = c; c = d; d = e;
        }
    }
    for (; x < pair_stop; x += 2) {
        const int64_t left = x / 2 - 2;
        const float* p = sr + left * 3;
        float* d0 = dr + x * 3;
        float* d1 = dr + (x + 1) * 3;
        for (int64_t ch = 0; ch < 3; ++ch) {
            const float s0 = p[ch], s1 = p[3 + ch], s2 = p[6 + ch], s3 = p[9 + ch], s4 = p[12 + ch];
            float ve = (s0 * e0 + s1 * e1) + s2 * e2;
            ve = (ve + s3 * e3) + 0.0f;
            d0[ch] = ve;
            float vo = (0.0f + s1 * e3) + s2 * e2;
            vo = (vo + s3 * e1) + s4 * e0;
            d1[ch] = vo;
        }
    }
}

void pyr_down_horiz_f32_3c_row_avx2(
    const float* sr, float* h_row, int64_t ix_stop, float d0, float d1
) {
    const __m256 vd0 = _mm256_set1_ps(d0);
    const __m256 vd1 = _mm256_set1_ps(d1);
    const int64_t safe_stop = (ix_stop > 1) ? (ix_stop - 1) : 1;
    int64_t x = 1;
    if (x + 1 < safe_stop) {
        __m256 prev_even = _mm256_set_m128(_mm_loadu_ps(sr + 3), _mm_setzero_ps());
        __m256 prev_odd = _mm256_set_m128(_mm_loadu_ps(sr + 6), _mm_setzero_ps());
        for (; x + 1 < safe_stop; x += 2) {
            const float* p = sr + (2 * x - 1) * 3;
            const __m256 even_pair = _mm256_set_m128(_mm_loadu_ps(p + 12), _mm_loadu_ps(p + 6));
            const __m256 odd_pair = _mm256_set_m128(_mm_loadu_ps(p + 15), _mm_loadu_ps(p + 9));
            const __m256 v02 = _mm256_permute2f128_ps(prev_even, even_pair, 0x21);
            const __m256 v13 = _mm256_permute2f128_ps(prev_odd, odd_pair, 0x21);
            __m256 v = _mm256_mul_ps(v02, vd0);
            v = _mm256_add_ps(v, _mm256_mul_ps(v13, vd1));
            v = _mm256_add_ps(v, _mm256_mul_ps(even_pair, vd1));
            v = _mm256_add_ps(v, _mm256_mul_ps(odd_pair, vd0));
            _mm_storeu_ps(h_row + x * 3, _mm256_castps256_ps128(v));
            _mm_storeu_ps(h_row + (x + 1) * 3, _mm256_extractf128_ps(v, 1));
            prev_even = even_pair;
            prev_odd = odd_pair;
        }
    }
    for (; x < ix_stop; ++x) {
        const float* p = sr + (2 * x - 1) * 3;
        float* dst = h_row + x * 3;
        for (int64_t c = 0; c < 3; ++c) {
            float v = p[c] * d0;
            v += p[3 + c] * d1;
            v += p[6 + c] * d1;
            dst[c] = v + p[9 + c] * d0;
        }
    }
}

void pyr_down_horiz_raw_3c_row_avx2(
    const void* sr, bool raw_is_u8, float* h_row, int64_t ix_stop,
    float factor, float d0, float d1
) {
    const __m256 vfac256 = _mm256_set1_ps(factor);
    const __m256 vd0 = _mm256_set1_ps(d0);
    const __m256 vd1 = _mm256_set1_ps(d1);
    const int64_t safe_stop = (ix_stop > 1) ? (ix_stop - 1) : 1;
    int64_t x = 1;
    if (raw_is_u8) {
        const uint8_t* r8 = static_cast<const uint8_t*>(sr);
        auto load4_pair = [vfac256](const uint8_t* p_lo, const uint8_t* p_hi) -> __m256 {
            int32_t a, b;
            std::memcpy(&a, p_lo, sizeof(a));
            std::memcpy(&b, p_hi, sizeof(b));
            return _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_setr_epi32(a, b, 0, 0))), vfac256);
        };
        if (x + 1 < safe_stop) {
            __m256 prev_even = load4_pair(r8 + 3, r8 + 3);
            __m256 prev_odd = load4_pair(r8 + 6, r8 + 6);
            for (; x + 1 < safe_stop; x += 2) {
                const uint8_t* p = r8 + (2 * x - 1) * 3;
                const __m256 even_pair = load4_pair(p + 6, p + 12);
                const __m256 odd_pair = load4_pair(p + 9, p + 15);
                const __m256 v02 = _mm256_permute2f128_ps(prev_even, even_pair, 0x21);
                const __m256 v13 = _mm256_permute2f128_ps(prev_odd, odd_pair, 0x21);
                __m256 v = _mm256_mul_ps(v02, vd0);
                v = _mm256_add_ps(v, _mm256_mul_ps(v13, vd1));
                v = _mm256_add_ps(v, _mm256_mul_ps(even_pair, vd1));
                v = _mm256_add_ps(v, _mm256_mul_ps(odd_pair, vd0));
                _mm_storeu_ps(h_row + x * 3, _mm256_castps256_ps128(v));
                _mm_storeu_ps(h_row + (x + 1) * 3, _mm256_extractf128_ps(v, 1));
                prev_even = even_pair;
                prev_odd = odd_pair;
            }
        }
        for (; x < ix_stop; ++x) {
            const uint8_t* p = r8 + (2 * x - 1) * 3;
            float* dst = h_row + x * 3;
            for (int64_t c = 0; c < 3; ++c) {
                float v = (static_cast<float>(p[c]) * factor) * d0;
                v += (static_cast<float>(p[3 + c]) * factor) * d1;
                v += (static_cast<float>(p[6 + c]) * factor) * d1;
                dst[c] = v + (static_cast<float>(p[9 + c]) * factor) * d0;
            }
        }
    } else {
        const uint16_t* r16 = static_cast<const uint16_t*>(sr);
        auto load4_pair = [vfac256](const uint16_t* p_lo, const uint16_t* p_hi) -> __m256 {
            const __m128i lo64 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(p_lo));
            const __m128i hi64 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(p_hi));
            return _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepu16_epi32(_mm_unpacklo_epi64(lo64, hi64))), vfac256);
        };
        if (x + 1 < safe_stop) {
            __m256 prev_even = load4_pair(r16 + 3, r16 + 3);
            __m256 prev_odd = load4_pair(r16 + 6, r16 + 6);
            for (; x + 1 < safe_stop; x += 2) {
                const uint16_t* p = r16 + (2 * x - 1) * 3;
                const __m256 even_pair = load4_pair(p + 6, p + 12);
                const __m256 odd_pair = load4_pair(p + 9, p + 15);
                const __m256 v02 = _mm256_permute2f128_ps(prev_even, even_pair, 0x21);
                const __m256 v13 = _mm256_permute2f128_ps(prev_odd, odd_pair, 0x21);
                __m256 v = _mm256_mul_ps(v02, vd0);
                v = _mm256_add_ps(v, _mm256_mul_ps(v13, vd1));
                v = _mm256_add_ps(v, _mm256_mul_ps(even_pair, vd1));
                v = _mm256_add_ps(v, _mm256_mul_ps(odd_pair, vd0));
                _mm_storeu_ps(h_row + x * 3, _mm256_castps256_ps128(v));
                _mm_storeu_ps(h_row + (x + 1) * 3, _mm256_extractf128_ps(v, 1));
                prev_even = even_pair;
                prev_odd = odd_pair;
            }
        }
        for (; x < ix_stop; ++x) {
            const uint16_t* p = r16 + (2 * x - 1) * 3;
            float* dst = h_row + x * 3;
            for (int64_t c = 0; c < 3; ++c) {
                float v = (static_cast<float>(p[c]) * factor) * d0;
                v += (static_cast<float>(p[3 + c]) * factor) * d1;
                v += (static_cast<float>(p[6 + c]) * factor) * d1;
                dst[c] = v + (static_cast<float>(p[9 + c]) * factor) * d0;
            }
        }
    }
}

#else

void pyr_down_vertical_row_f32_avx2(const float*, const float*, const float*, const float*, float*, int64_t, float, float) {}
void pyr_reconstruct_row_f32_avx2(const float*, const float*, const float*, const float*, const float*, float*, int64_t, float, float, float, float, float, float) {}
void pyr_reconstruct_pair_f32_avx2(const float*, const float*, const float*, const float*, const float*, float*, float*, int64_t, float, float, float, float, float) {}
void pyr_reconstruct_output_row_avx2(const float*, const float*, const float*, const float*, const float*, const float*, void*, bool, int64_t, float, float, float, float, float, float) {}
void pyr_reconstruct_output_pair_avx2(const float*, const float*, const float*, const float*, const float*, const float*, const float*, void*, void*, bool, int64_t, float, float, float, float, float) {}
void pyr_detail_weight_3c_f32_avx2(const float*, const float*, const float*, const float*, const float*, float*, uint16_t*, int64_t, float, float, float, float, float, float, float, bool) {}
void pyr_detail_weight_3c_pair_f32_avx2(const float*, const float*, const float*, const float*, const float*, float*, float*, uint16_t*, uint16_t*, int64_t, float, float, float, float, float, float) {}
void pyr_detail_first_3c_f32_avx2(const float*, const float*, const float*, const float*, const float*, const float*, float*, uint16_t*, int64_t, float, float, float, float, float, float, float, bool) {}
void pyr_detail_first_3c_pair_f32_avx2(const float*, const float*, const float*, const float*, const float*, const float*, const float*, float*, float*, uint16_t*, uint16_t*, int64_t, float, float, float, float, float, float) {}
void pyr_detail_unfiltered_merge_3c_f32_avx2(const float*, const float*, const float*, const float*, const float*, const float*, float*, uint16_t*, uint16_t*, int64_t, uint16_t, bool, float, float, float, float, float, float, float, bool) {}
void pyr_level0_weights_3c_f32_from_raw_avx2(const float*, const float*, const float*, const float*, const float*, const void*, bool, uint16_t*, int64_t, float, float, float, float, float, float, float, float, bool) {}
void pyr_level0_weights_3c_pair_from_raw_avx2(const float*, const float*, const float*, const float*, const float*, const void*, const void*, bool, uint16_t*, uint16_t*, int64_t, float, float, float, float, float, float, float) {}
void pyr_level0_first_3c_from_raw_avx2(const float*, const float*, const float*, const float*, const float*, const void*, bool, float*, uint16_t*, int64_t, float, float, float, float, float, float, float, float, bool) {}
void pyr_level0_first_3c_pair_from_raw_avx2(const float*, const float*, const float*, const float*, const float*, const void*, const void*, bool, float*, float*, uint16_t*, uint16_t*, int64_t, float, float, float, float, float, float, float) {}
void pyr_level0_unfiltered_merge_3c_from_raw_avx2(const float*, const float*, const float*, const float*, const float*, const void*, bool, float*, uint16_t*, uint16_t*, int64_t, float, uint16_t, bool, float, float, float, float, float, float, float, bool) {}
void pyr_down_horiz_raw_3c_row_avx2(const void*, bool, float*, int64_t, float, float, float) {}
bool pyr_any_gt_u16_avx2(const uint16_t*, const uint16_t*, int64_t) { return false; }
void pyr_level0_merge_3c_row_avx2(const uint16_t*, uint16_t*, uint16_t*, const float*, const float*, const float*, const float*, const float*, const void*, bool, float*, int64_t, float, uint16_t, bool, float, float, float, float, float, float) {}
void pyr_level0_merge_3c_span_avx2(const uint16_t*, uint16_t*, uint16_t*, const float*, const float*, const float*, const float*, const float*, const void*, bool, float*, int64_t, int64_t, float, uint16_t, bool, float, float, float, float, float, float) {}
void pyr_merge_f32_3c_row_avx2(const uint16_t*, uint16_t*, uint16_t*, const float*, float*, int64_t, uint16_t) {}
void pyr_output_f32_to_u8_row_avx2(const float*, uint8_t*, int64_t) {}
void pyr_output_f32_to_f32_row_avx2(const float*, float*, int64_t) {}
void pyr_up_horiz_1c_row_avx2(const float*, float*, int64_t, int64_t, float, float, float, float) {}
void pyr_up_horiz_3c_row_avx2(const float*, float*, int64_t, int64_t, float, float, float, float) {}
void pyr_down_horiz_f32_3c_row_avx2(const float*, float*, int64_t, float, float) {}

#endif

}  // namespace simd
}  // namespace openfocus
