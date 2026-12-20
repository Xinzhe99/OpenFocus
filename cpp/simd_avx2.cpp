#include "alignment_kernels.hpp"
#include "simd_dispatch.hpp"
#include "thread_pool.hpp"
#include "thread_scratch.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <climits>
#include <cmath>
#include <cstring>
#include <limits>
#include <type_traits>
#include <vector>

#if defined(__x86_64__) || defined(_M_X64)
#define OPENFOCUS_X86_64 1
#include <immintrin.h>
#if defined(_MSC_VER)
#include <intrin.h>
#else
#include <cpuid.h>
#endif
#else
#define OPENFOCUS_X86_64 0
#endif

namespace openfocus {
namespace simd {
namespace {

std::atomic<bool> g_force_scalar{false};

struct DepthSimdScratch {
    std::vector<uint16_t> first_u16, source, guide, output;
    std::vector<uint32_t> first_u32, acc;
};

struct CpuFeatures {
    bool avx2 = false;
    bool fma = false;
};

CpuFeatures detect_cpu_features() {
#if OPENFOCUS_X86_64
    int info1[4] = {0, 0, 0, 0};
#if defined(_MSC_VER)
    __cpuid(info1, 0);
    const int max_leaf = info1[0];
    if (max_leaf < 7) {
        return {};
    }
    __cpuidex(info1, 1, 0);
#else
    unsigned int eax = 0, ebx = 0, ecx = 0, edx = 0;
    if (!__get_cpuid(0, &eax, &ebx, &ecx, &edx) || eax < 7) {
        return {};
    }
    __cpuid_count(1, 0, eax, ebx, ecx, edx);
    info1[0] = static_cast<int>(eax);
    info1[1] = static_cast<int>(ebx);
    info1[2] = static_cast<int>(ecx);
    info1[3] = static_cast<int>(edx);
#endif
    const uint32_t ecx1 = static_cast<uint32_t>(info1[2]);
    if ((ecx1 & (1u << 27)) == 0 || (ecx1 & (1u << 28)) == 0) {
        return {};
    }
    uint64_t xcr0 = 0;
#if defined(_MSC_VER)
    xcr0 = _xgetbv(0);
#else
    uint32_t xlo = 0, xhi = 0;
    __asm__ volatile("xgetbv" : "=a"(xlo), "=d"(xhi) : "c"(0));
    xcr0 = (static_cast<uint64_t>(xhi) << 32) | xlo;
#endif
    if ((xcr0 & 0x6ull) != 0x6ull) {
        return {};
    }
    uint32_t ebx7 = 0;
#if defined(_MSC_VER)
    int info7[4] = {0, 0, 0, 0};
    __cpuidex(info7, 7, 0);
    ebx7 = static_cast<uint32_t>(info7[1]);
#else
    __cpuid_count(7, 0, eax, ebx, ecx, edx);
    ebx7 = ebx;
#endif
    const bool has_avx2 = (ebx7 & (1u << 5)) != 0;
    const bool has_fma = has_avx2 && ((ecx1 & (1u << 12)) != 0);
    return {has_avx2, has_fma};
#else
    return {};
#endif
}

const CpuFeatures& cpu_features() {
    static const CpuFeatures kFeatures = detect_cpu_features();
    return kFeatures;
}

#if OPENFOCUS_X86_64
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
#endif

}

bool use_avx2() {
    return !g_force_scalar.load(std::memory_order_relaxed) && cpu_features().avx2;
}

bool use_avx2_fma() {
    return !g_force_scalar.load(std::memory_order_relaxed) && cpu_features().fma;
}

bool use_simd() {
    return use_avx2() || use_neon();
}

void set_force_scalar(bool force) {
    g_force_scalar.store(force, std::memory_order_relaxed);
}

bool is_force_scalar() {
    return g_force_scalar.load(std::memory_order_relaxed);
}

std::string simd_info() {
    if (use_avx2_fma()) {
        return "AVX2+FMA";
    }
    return use_avx2() ? "AVX2" : use_neon() ? "NEON" : "Scalar";
}

#if OPENFOCUS_X86_64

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

void depth_axis_iir_y_unguided_avx2(
    const uint16_t* src, int64_t src_sy,
    uint16_t* out, int64_t out_sy,
    int64_t h, int64_t left, int64_t cols, int64_t cnt,
    uint32_t q, uint32_t t
) {
    const uint32_t t16 = t * 16u;
    const uint32_t t_plus_q = t + q;
    auto& first = thread_scratch<DepthSimdScratch>().first_u16;
    const size_t first_sz = static_cast<size_t>(h) * static_cast<size_t>(cols);
    if (first.size() < first_sz) {
        first.resize(first_sz);
    } else if (first.capacity() > (1u << 19) && first_sz <= (1u << 17)) {
        std::vector<uint16_t>(first_sz).swap(first);
    }

    const __m256i v_t16 = _mm256_set1_epi32(static_cast<int32_t>(t16));
    const __m256i v_q = _mm256_set1_epi32(static_cast<int32_t>(q));
    const __m256i v_2048 = _mm256_set1_epi32(2048);
    const __m256i v_4 = _mm256_set1_epi32(4);
    const __m256i v_3 = _mm256_set1_epi32(3);
    const __m256i v_1 = _mm256_set1_epi32(1);

    if (cols == 32 && cnt <= 65536) {
        __m256i s0 = _mm256_setzero_si256();
        __m256i s1 = _mm256_setzero_si256();
        __m256i s2 = _mm256_setzero_si256();
        __m256i s3 = _mm256_setzero_si256();
        for (int64_t y = 0; y < cnt; ++y) {
            const uint16_t* sr = src + y * src_sy + left;
            s0 = _mm256_add_epi32(s0, _mm256_cvtepu16_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(sr))));
            s1 = _mm256_add_epi32(s1, _mm256_cvtepu16_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(sr + 8))));
            s2 = _mm256_add_epi32(s2, _mm256_cvtepu16_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(sr + 16))));
            s3 = _mm256_add_epi32(s3, _mm256_cvtepu16_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(sr + 24))));
        }
        alignas(32) uint32_t init_s[32];
        _mm256_store_si256(reinterpret_cast<__m256i*>(init_s), s0);
        _mm256_store_si256(reinterpret_cast<__m256i*>(init_s + 8), s1);
        _mm256_store_si256(reinterpret_cast<__m256i*>(init_s + 16), s2);
        _mm256_store_si256(reinterpret_cast<__m256i*>(init_s + 24), s3);
        for (int c = 0; c < 32; ++c) {
            const uint64_t init = ((static_cast<uint64_t>(init_s[c]) << 4u) / static_cast<uint64_t>(cnt)) * t_plus_q;
            init_s[c] = static_cast<uint32_t>(init & 0xffffffffu);
        }
        __m256i a0 = _mm256_load_si256(reinterpret_cast<const __m256i*>(init_s));
        __m256i a1 = _mm256_load_si256(reinterpret_cast<const __m256i*>(init_s + 8));
        __m256i a2 = _mm256_load_si256(reinterpret_cast<const __m256i*>(init_s + 16));
        __m256i a3 = _mm256_load_si256(reinterpret_cast<const __m256i*>(init_s + 24));

        __m256i fv0 = _mm256_setzero_si256();
        __m256i fv1 = _mm256_setzero_si256();
        __m256i fv2 = _mm256_setzero_si256();
        __m256i fv3 = _mm256_setzero_si256();

        for (int64_t y = 0; y < h; ++y) {
            const uint16_t* sr = src + y * src_sy + left;
            uint16_t* fr = first.data() + y * 32;

            const __m256i inn0 = _mm256_mullo_epi32(_mm256_cvtepu16_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(sr))), v_t16);
            const __m256i inn1 = _mm256_mullo_epi32(_mm256_cvtepu16_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(sr + 8))), v_t16);
            const __m256i inn2 = _mm256_mullo_epi32(_mm256_cvtepu16_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(sr + 16))), v_t16);
            const __m256i inn3 = _mm256_mullo_epi32(_mm256_cvtepu16_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(sr + 24))), v_t16);

            const __m256i st0 = _mm256_srli_epi32(_mm256_add_epi32(_mm256_add_epi32(a0, v_2048), inn0), 12);
            const __m256i st1 = _mm256_srli_epi32(_mm256_add_epi32(_mm256_add_epi32(a1, v_2048), inn1), 12);
            const __m256i st2 = _mm256_srli_epi32(_mm256_add_epi32(_mm256_add_epi32(a2, v_2048), inn2), 12);
            const __m256i st3 = _mm256_srli_epi32(_mm256_add_epi32(_mm256_add_epi32(a3, v_2048), inn3), 12);

            fv0 = _mm256_srli_epi32(_mm256_add_epi32(st0, v_4), 4);
            fv1 = _mm256_srli_epi32(_mm256_add_epi32(st1, v_4), 4);
            fv2 = _mm256_srli_epi32(_mm256_add_epi32(st2, v_4), 4);
            fv3 = _mm256_srli_epi32(_mm256_add_epi32(st3, v_4), 4);

            const __m256i p01 = _mm256_permute4x64_epi64(_mm256_packus_epi32(fv0, fv1), 0xD8);
            const __m256i p23 = _mm256_permute4x64_epi64(_mm256_packus_epi32(fv2, fv3), 0xD8);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(fr), p01);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(fr + 16), p23);

            a0 = _mm256_add_epi32(_mm256_mullo_epi32(st0, v_q), inn0);
            a1 = _mm256_add_epi32(_mm256_mullo_epi32(st1, v_q), inn1);
            a2 = _mm256_add_epi32(_mm256_mullo_epi32(st2, v_q), inn2);
            a3 = _mm256_add_epi32(_mm256_mullo_epi32(st3, v_q), inn3);
        }

        const __m256i v_tpq = _mm256_set1_epi32(static_cast<int32_t>(t_plus_q));
        const uint16_t* last_fr = first.data() + (h - 1) * 32;
        a0 = _mm256_mullo_epi32(_mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(last_fr))), 4), v_tpq);
        a1 = _mm256_mullo_epi32(_mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(last_fr + 8))), 4), v_tpq);
        a2 = _mm256_mullo_epi32(_mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(last_fr + 16))), 4), v_tpq);
        a3 = _mm256_mullo_epi32(_mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(last_fr + 24))), 4), v_tpq);

        for (int64_t y = h - 1; y >= 0; --y) {
            const uint16_t* sr = src + y * src_sy + left;
            const uint16_t* fr = first.data() + y * 32;
            uint16_t* orow = out + y * out_sy + left;

            const __m256i inn0 = _mm256_mullo_epi32(_mm256_cvtepu16_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(sr))), v_t16);
            const __m256i inn1 = _mm256_mullo_epi32(_mm256_cvtepu16_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(sr + 8))), v_t16);
            const __m256i inn2 = _mm256_mullo_epi32(_mm256_cvtepu16_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(sr + 16))), v_t16);
            const __m256i inn3 = _mm256_mullo_epi32(_mm256_cvtepu16_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(sr + 24))), v_t16);

            const __m256i f0 = _mm256_cvtepu16_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(fr)));
            const __m256i f1 = _mm256_cvtepu16_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(fr + 8)));
            const __m256i f2 = _mm256_cvtepu16_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(fr + 16)));
            const __m256i f3 = _mm256_cvtepu16_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(fr + 24)));

            const __m256i st0 = _mm256_srli_epi32(_mm256_add_epi32(_mm256_add_epi32(a0, v_2048), inn0), 12);
            const __m256i st1 = _mm256_srli_epi32(_mm256_add_epi32(_mm256_add_epi32(a1, v_2048), inn1), 12);
            const __m256i st2 = _mm256_srli_epi32(_mm256_add_epi32(_mm256_add_epi32(a2, v_2048), inn2), 12);
            const __m256i st3 = _mm256_srli_epi32(_mm256_add_epi32(_mm256_add_epi32(a3, v_2048), inn3), 12);

            const __m256i ov0 = _mm256_srli_epi32(_mm256_add_epi32(_mm256_add_epi32(_mm256_srli_epi32(_mm256_add_epi32(st0, v_3), 4), v_1), f0), 1);
            const __m256i ov1 = _mm256_srli_epi32(_mm256_add_epi32(_mm256_add_epi32(_mm256_srli_epi32(_mm256_add_epi32(st1, v_3), 4), v_1), f1), 1);
            const __m256i ov2 = _mm256_srli_epi32(_mm256_add_epi32(_mm256_add_epi32(_mm256_srli_epi32(_mm256_add_epi32(st2, v_3), 4), v_1), f2), 1);
            const __m256i ov3 = _mm256_srli_epi32(_mm256_add_epi32(_mm256_add_epi32(_mm256_srli_epi32(_mm256_add_epi32(st3, v_3), 4), v_1), f3), 1);

            const __m256i p01 = _mm256_permute4x64_epi64(_mm256_packus_epi32(ov0, ov1), 0xD8);
            const __m256i p23 = _mm256_permute4x64_epi64(_mm256_packus_epi32(ov2, ov3), 0xD8);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(orow), p01);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(orow + 16), p23);

            a0 = _mm256_add_epi32(_mm256_mullo_epi32(st0, v_q), inn0);
            a1 = _mm256_add_epi32(_mm256_mullo_epi32(st1, v_q), inn1);
            a2 = _mm256_add_epi32(_mm256_mullo_epi32(st2, v_q), inn2);
            a3 = _mm256_add_epi32(_mm256_mullo_epi32(st3, v_q), inn3);
        }
        return;
    }

    uint64_t sums64[64] = {};
    uint32_t acc[64] = {};
    for (int64_t y = 0; y < cnt; ++y) {
        const uint16_t* sr = src + y * src_sy + left;
        for (int64_t c = 0; c < cols; ++c) {
            sums64[c] += static_cast<uint64_t>(sr[c]);
        }
    }
    for (int64_t c = 0; c < cols; ++c) {
        const uint64_t init = ((sums64[c] << 4u) / static_cast<uint64_t>(cnt)) * t_plus_q;
        acc[c] = static_cast<uint32_t>(init & 0xffffffffu);
    }

    const int64_t vec_cols = cols & ~int64_t{7};
    for (int64_t y = 0; y < h; ++y) {
        const uint16_t* sr = src + y * src_sy + left;
        uint16_t* fr = first.data() + y * cols;
        for (int64_t c = 0; c < vec_cols; c += 8) {
            const __m256i sv = _mm256_cvtepu16_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(sr + c)));
            const __m256i inn = _mm256_mullo_epi32(sv, v_t16);
            const __m256i a = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(acc + c));
            const __m256i st = _mm256_srli_epi32(_mm256_add_epi32(_mm256_add_epi32(a, v_2048), inn), 12);
            const __m256i fv = _mm256_srli_epi32(_mm256_add_epi32(st, v_4), 4);
            const __m256i p16 = _mm256_permute4x64_epi64(_mm256_packus_epi32(fv, fv), 0xD8);
            _mm_storeu_si128(reinterpret_cast<__m128i*>(fr + c), _mm256_castsi256_si128(p16));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(acc + c),
                                _mm256_add_epi32(_mm256_mullo_epi32(st, v_q), inn));
        }
        for (int64_t c = vec_cols; c < cols; ++c) {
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
        for (int64_t c = 0; c < vec_cols; c += 8) {
            const __m256i sv = _mm256_cvtepu16_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(sr + c)));
            const __m256i f32 = _mm256_cvtepu16_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(fr + c)));
            const __m256i inn = _mm256_mullo_epi32(sv, v_t16);
            const __m256i a = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(acc + c));
            const __m256i st = _mm256_srli_epi32(_mm256_add_epi32(_mm256_add_epi32(a, v_2048), inn), 12);
            const __m256i term = _mm256_srli_epi32(_mm256_add_epi32(st, v_3), 4);
            const __m256i ov = _mm256_srli_epi32(_mm256_add_epi32(_mm256_add_epi32(term, v_1), f32), 1);
            const __m256i p16 = _mm256_permute4x64_epi64(_mm256_packus_epi32(ov, ov), 0xD8);
            _mm_storeu_si128(reinterpret_cast<__m128i*>(orow + c), _mm256_castsi256_si128(p16));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(acc + c),
                                _mm256_add_epi32(_mm256_mullo_epi32(st, v_q), inn));
        }
        for (int64_t c = vec_cols; c < cols; ++c) {
            const uint32_t inn = static_cast<uint32_t>(sr[c]) * t16;
            const uint32_t st = (acc[c] + 2048u + inn) >> 12u;
            orow[c] = static_cast<uint16_t>((((st + 3u) >> 4u) + 1u + static_cast<uint32_t>(fr[c])) >> 1u);
            acc[c] = st * q + inn;
        }
    }
}

void depth_axis_iir_y_guided_avx2(
    const uint16_t* src, int64_t src_sy,
    const uint16_t* guide, int64_t guide_sy,
    uint16_t* out, int64_t out_sy,
    int64_t h, int64_t left, int64_t cols, int64_t cnt,
    uint32_t tm, uint32_t tl
) {
    auto& scratch = thread_scratch<DepthSimdScratch>();
    auto& first = scratch.first_u32;
    auto& acc = scratch.acc;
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
    for (int64_t c = 0; c < cols; ++c) {
        acc[c] = static_cast<uint32_t>((static_cast<uint64_t>(acc[c]) << 4u) / static_cast<uint64_t>(cnt));
    }

    const __m256i v_65536 = _mm256_set1_epi32(65536);
    const __m256i v_4096 = _mm256_set1_epi32(4096);
    const __m256i v_2048 = _mm256_set1_epi32(2048);
    const __m256i v_tl = _mm256_set1_epi32(static_cast<int32_t>(tl));
    const __m256i v_tm = _mm256_set1_epi32(static_cast<int32_t>(tm));
    const __m256i v_4 = _mm256_set1_epi32(4);
    const __m256i v_3 = _mm256_set1_epi32(3);
    const __m256i v_1 = _mm256_set1_epi32(1);
    const int64_t vec_cols = cols & ~int64_t{7};

    {
        const uint16_t* sr0 = src + left;
        const uint16_t* gr0 = guide + left;
        uint32_t* fr0 = first.data();
        for (int64_t c = 0; c < vec_cols; c += 8) {
            const __m256i v = _mm256_cvtepu16_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(sr0 + c)));
            const __m256i s = _mm256_cvtepu16_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(gr0 + c)));
            const __m256i a = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(acc.data() + c));
            const __m256i amt = _mm256_srli_epi32(
                _mm256_add_epi32(_mm256_mullo_epi32(_mm256_sub_epi32(v_65536, s), v_tl),
                                 _mm256_mullo_epi32(s, v_tm)), 16);
            const __m256i coef = _mm256_sub_epi32(v_4096, _mm256_slli_epi32(amt, 1));
            const __m256i num = _mm256_add_epi32(
                _mm256_add_epi32(_mm256_mullo_epi32(coef, a), v_2048),
                _mm256_mullo_epi32(_mm256_add_epi32(v, v), _mm256_slli_epi32(amt, 4)));
            const __m256i st = _mm256_srli_epi32(num, 12);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(acc.data() + c), st);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(fr0 + c),
                                _mm256_srli_epi32(_mm256_add_epi32(st, v_4), 4));
        }
        for (int64_t c = vec_cols; c < cols; ++c) {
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
        for (int64_t c = 0; c < vec_cols; c += 8) {
            const __m256i v = _mm256_cvtepu16_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(sr + c)));
            const __m256i p = _mm256_cvtepu16_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(pr + c)));
            const __m256i s = _mm256_cvtepu16_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(gr + c)));
            const __m256i a = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(acc.data() + c));
            const __m256i amt = _mm256_srli_epi32(
                _mm256_add_epi32(_mm256_mullo_epi32(_mm256_sub_epi32(v_65536, s), v_tl),
                                 _mm256_mullo_epi32(s, v_tm)), 16);
            const __m256i coef = _mm256_sub_epi32(v_4096, _mm256_slli_epi32(amt, 1));
            const __m256i num = _mm256_add_epi32(
                _mm256_add_epi32(_mm256_mullo_epi32(coef, a), v_2048),
                _mm256_mullo_epi32(_mm256_add_epi32(v, p), _mm256_slli_epi32(amt, 4)));
            const __m256i st = _mm256_srli_epi32(num, 12);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(acc.data() + c), st);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(fr + c),
                                _mm256_srli_epi32(_mm256_add_epi32(st, v_4), 4));
        }
        for (int64_t c = vec_cols; c < cols; ++c) {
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
        for (int64_t c = 0; c < vec_cols; c += 8) {
            const __m256i v = _mm256_cvtepu16_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(sr + c)));
            const __m256i p = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(fr + c));
            const __m256i s = _mm256_cvtepu16_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(gr + c)));
            const __m256i a = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(acc.data() + c));
            const __m256i amt = _mm256_srli_epi32(
                _mm256_add_epi32(_mm256_mullo_epi32(_mm256_sub_epi32(v_65536, s), v_tl),
                                 _mm256_mullo_epi32(s, v_tm)), 16);
            const __m256i coef = _mm256_sub_epi32(v_4096, _mm256_slli_epi32(amt, 1));
            const __m256i num = _mm256_add_epi32(
                _mm256_add_epi32(_mm256_mullo_epi32(coef, a), v_2048),
                _mm256_mullo_epi32(_mm256_add_epi32(v, p), _mm256_slli_epi32(amt, 4)));
            const __m256i st = _mm256_srli_epi32(num, 12);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(acc.data() + c), st);
            const __m256i ov = _mm256_srli_epi32(
                _mm256_add_epi32(_mm256_add_epi32(_mm256_srli_epi32(_mm256_add_epi32(st, v_3), 4), v_1), p), 1);
            const __m256i p16 = _mm256_permute4x64_epi64(_mm256_packus_epi32(ov, ov), 0xD8);
            _mm_storeu_si128(reinterpret_cast<__m128i*>(orow + c), _mm256_castsi256_si128(p16));
        }
        for (int64_t c = vec_cols; c < cols; ++c) {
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
        for (int64_t c = 0; c < vec_cols; c += 8) {
            const __m256i v = _mm256_cvtepu16_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(sr + c)));
            const __m256i p = _mm256_cvtepu16_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(pr + c)));
            const __m256i s = _mm256_cvtepu16_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(gr + c)));
            const __m256i f = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(fr + c));
            const __m256i a = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(acc.data() + c));
            const __m256i amt = _mm256_srli_epi32(
                _mm256_add_epi32(_mm256_mullo_epi32(_mm256_sub_epi32(v_65536, s), v_tl),
                                 _mm256_mullo_epi32(s, v_tm)), 16);
            const __m256i coef = _mm256_sub_epi32(v_4096, _mm256_slli_epi32(amt, 1));
            const __m256i num = _mm256_add_epi32(
                _mm256_add_epi32(_mm256_mullo_epi32(coef, a), v_2048),
                _mm256_mullo_epi32(_mm256_add_epi32(v, p), _mm256_slli_epi32(amt, 4)));
            const __m256i st = _mm256_srli_epi32(num, 12);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(acc.data() + c), st);
            const __m256i ov = _mm256_srli_epi32(
                _mm256_add_epi32(_mm256_add_epi32(_mm256_srli_epi32(_mm256_add_epi32(st, v_3), 4), v_1), f), 1);
            const __m256i p16 = _mm256_permute4x64_epi64(_mm256_packus_epi32(ov, ov), 0xD8);
            _mm_storeu_si128(reinterpret_cast<__m128i*>(orow + c), _mm256_castsi256_si128(p16));
        }
        for (int64_t c = vec_cols; c < cols; ++c) {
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

void select_a_combine_m2_to_m5_avx2(
    const uint32_t* da2, const uint32_t* db2, uint32_t* m2, uint32_t wy2, uint32_t fy2,
    const uint32_t* da3, const uint32_t* db3, uint32_t* m3, uint32_t wy3, uint32_t fy3,
    const uint32_t* da4, const uint32_t* db4, uint32_t* m4, uint32_t wy4, uint32_t fy4,
    const uint32_t* da5, const uint32_t* db5, uint32_t* m5, uint32_t wy5, uint32_t fy5,
    int64_t n_out
) {
    const __m256i vwy2 = _mm256_set1_epi32(static_cast<int32_t>(wy2));
    const __m256i vfy2 = _mm256_set1_epi32(static_cast<int32_t>(fy2));
    const __m256i vwy3 = _mm256_set1_epi32(static_cast<int32_t>(wy3));
    const __m256i vfy3 = _mm256_set1_epi32(static_cast<int32_t>(fy3));
    const __m256i vwy4 = _mm256_set1_epi32(static_cast<int32_t>(wy4));
    const __m256i vfy4 = _mm256_set1_epi32(static_cast<int32_t>(fy4));
    const __m256i vwy5 = _mm256_set1_epi32(static_cast<int32_t>(wy5));
    const __m256i vfy5 = _mm256_set1_epi32(static_cast<int32_t>(fy5));
    int64_t j = 0;
    for (; j + 8 <= n_out; j += 8) {
        const auto step = [j](const uint32_t* da, const uint32_t* db, uint32_t* dst, __m256i wy, __m256i fy) {
            const __m256i a = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(da + j));
            const __m256i b = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(db + j));
            const __m256i r = _mm256_add_epi32(_mm256_mullo_epi32(a, wy), _mm256_mullo_epi32(b, fy));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + j), r);
        };
        step(da2, db2, m2, vwy2, vfy2);
        step(da3, db3, m3, vwy3, vfy3);
        step(da4, db4, m4, vwy4, vfy4);
        step(da5, db5, m5, vwy5, vfy5);
    }
    for (; j < n_out; ++j) {
        m2[j] = da2[j] * wy2 + db2[j] * fy2;
        m3[j] = da3[j] * wy3 + db3[j] * fy3;
        m4[j] = da4[j] * wy4 + db4[j] * fy4;
        m5[j] = da5[j] * wy5 + db5[j] * fy5;
    }
}

void select_a_response_pairs_avx2(
    const void* g_row, bool g_is_u16,
    const uint32_t* m0, const uint32_t* m1,
    const uint32_t* m2, const uint32_t* m3,
    const uint32_t* m4, const uint32_t* m5,
    int32_t* response, int64_t full_pairs
) {
    const uint16_t* g16 = static_cast<const uint16_t*>(g_row);
    const int32_t* g32 = static_cast<const int32_t*>(g_row);
    const __m256i v3 = _mm256_set1_epi32(3);
    const __m256i v8 = _mm256_set1_epi32(8);
    const __m256i v32 = _mm256_set1_epi32(32);
    const __m256i v128 = _mm256_set1_epi32(128);
    const __m256i v512 = _mm256_set1_epi32(512);
    const __m256i v2048 = _mm256_set1_epi32(2048);
    const __m256i v_mask16 = _mm256_set1_epi32(0x0000FFFF);

    int64_t j = 0;
    for (; j + 8 <= full_pairs; j += 8) {
        const int64_t ev = 2 * j;
        __m256i ge, go;
        if (g_is_u16) {
            const __m256i raw = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(g16 + ev));
            ge = _mm256_and_si256(raw, v_mask16);
            go = _mm256_srli_epi32(raw, 16);
        } else {
            const __m256 p0 = _mm256_loadu_ps(reinterpret_cast<const float*>(g32 + ev));
            const __m256 p1 = _mm256_loadu_ps(reinterpret_cast<const float*>(g32 + ev + 8));
            ge = _mm256_permute4x64_epi64(_mm256_castps_si256(_mm256_shuffle_ps(p0, p1, 0x88)), 0xD8);
            go = _mm256_permute4x64_epi64(_mm256_castps_si256(_mm256_shuffle_ps(p0, p1, 0xDD)), 0xD8);
        }
        const __m256i a0l = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(m0 + j));
        const __m256i a0c = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(m0 + j + 1));
        const __m256i a0r = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(m0 + j + 2));
        const __m256i a0c3 = _mm256_mullo_epi32(a0c, v3);
        const __m256i d0 = _mm256_sub_epi32(_mm256_slli_epi32(ge, 4), _mm256_add_epi32(a0l, a0c3));
        const __m256i d1 = _mm256_sub_epi32(_mm256_slli_epi32(go, 4), _mm256_add_epi32(a0c3, a0r));
        __m256i s0 = _mm256_abs_epi32(d0);
        __m256i s1 = _mm256_abs_epi32(d1);

        const __m256i a1l = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(m1 + j));
        const __m256i a1c = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(m1 + j + 1));
        const __m256i a1r = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(m1 + j + 2));
        const __m256i a1c3 = _mm256_mullo_epi32(a1c, v3);
        s0 = _mm256_add_epi32(s0, _mm256_srli_epi32(_mm256_add_epi32(_mm256_add_epi32(a1l, a1c3), v8), 4));
        s1 = _mm256_add_epi32(s1, _mm256_srli_epi32(_mm256_add_epi32(_mm256_add_epi32(a1c3, a1r), v8), 4));

        const auto accum = [&](const uint32_t* m, __m256i bias, int shift) {
            const __m256i l = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(m + j));
            const __m256i r = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(m + j + 1));
            const __m256i l3 = _mm256_mullo_epi32(l, v3);
            const __m256i r3 = _mm256_mullo_epi32(r, v3);
            s0 = _mm256_add_epi32(s0, _mm256_srli_epi32(_mm256_add_epi32(_mm256_add_epi32(l3, r), bias), shift));
            s1 = _mm256_add_epi32(s1, _mm256_srli_epi32(_mm256_add_epi32(_mm256_add_epi32(l, r3), bias), shift));
        };
        accum(m2, v32, 6);
        accum(m3, v128, 8);
        accum(m4, v512, 10);
        accum(m5, v2048, 12);

        const __m256i u0 = _mm256_unpacklo_epi32(s0, s1);
        const __m256i u1 = _mm256_unpackhi_epi32(s0, s1);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(response + ev), _mm256_permute2x128_si256(u0, u1, 0x20));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(response + ev + 8), _mm256_permute2x128_si256(u0, u1, 0x31));
    }
    for (; j < full_pairs; ++j) {
        const int64_t ev = 2 * j;
        const uint32_t gev = g_is_u16 ? static_cast<uint32_t>(g16[ev]) : static_cast<uint32_t>(g32[ev]);
        const uint32_t god = g_is_u16 ? static_cast<uint32_t>(g16[ev + 1]) : static_cast<uint32_t>(g32[ev + 1]);
        const uint32_t a0_l = m0[j], a0_c = m0[j + 1], a0_r = m0[j + 2];
        const uint32_t a1_l = m1[j], a1_c = m1[j + 1], a1_r = m1[j + 2];
        const int32_t d0 = static_cast<int32_t>(gev << 4u) - static_cast<int32_t>(a0_l + a0_c * 3u);
        const int32_t d1 = static_cast<int32_t>(god << 4u) - static_cast<int32_t>(a0_c * 3u + a0_r);
        int32_t s0 = (d0 < 0) ? -d0 : d0;
        int32_t s1 = (d1 < 0) ? -d1 : d1;
        s0 += static_cast<int32_t>((a1_l + a1_c * 3u + 8u) >> 4u);
        s1 += static_cast<int32_t>((a1_c * 3u + a1_r + 8u) >> 4u);
        s0 += static_cast<int32_t>((m2[j] * 3u + m2[j + 1] + 32u) >> 6u);
        s1 += static_cast<int32_t>((m2[j] + m2[j + 1] * 3u + 32u) >> 6u);
        s0 += static_cast<int32_t>((m3[j] * 3u + m3[j + 1] + 128u) >> 8u);
        s1 += static_cast<int32_t>((m3[j] + m3[j + 1] * 3u + 128u) >> 8u);
        s0 += static_cast<int32_t>((m4[j] * 3u + m4[j + 1] + 512u) >> 10u);
        s1 += static_cast<int32_t>((m4[j] + m4[j + 1] * 3u + 512u) >> 10u);
        s0 += static_cast<int32_t>((m5[j] * 3u + m5[j + 1] + 2048u) >> 12u);
        s1 += static_cast<int32_t>((m5[j] + m5[j + 1] * 3u + 2048u) >> 12u);
        response[ev] = s0;
        response[ev + 1] = s1;
    }
}

uint64_t sum_u8_row_avx2(const uint8_t* p, int64_t n) {
    const __m256i zero = _mm256_setzero_si256();
    __m256i acc = zero;
    int64_t i = 0;
    for (; i + 32 <= n; i += 32) {
        const __m256i v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p + i));
        acc = _mm256_add_epi64(acc, _mm256_sad_epu8(v, zero));
    }
    alignas(32) uint64_t parts[4];
    _mm256_store_si256(reinterpret_cast<__m256i*>(parts), acc);
    uint64_t total = parts[0] + parts[1] + parts[2] + parts[3];
    for (; i < n; ++i) {
        total += p[i];
    }
    return total;
}

uint64_t sum_u16_row_avx2(const uint16_t* p, int64_t n) {
    const __m256i zero = _mm256_setzero_si256();
    const __m256i low_mask = _mm256_set1_epi16(0x00FF);
    __m256i acc_lo = zero;
    __m256i acc_hi = zero;
    int64_t i = 0;
    for (; i + 16 <= n; i += 16) {
        const __m256i v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p + i));
        acc_lo = _mm256_add_epi64(acc_lo, _mm256_sad_epu8(_mm256_and_si256(v, low_mask), zero));
        acc_hi = _mm256_add_epi64(acc_hi, _mm256_sad_epu8(_mm256_srli_epi16(v, 8), zero));
    }
    alignas(32) uint64_t lo[4], hi[4];
    _mm256_store_si256(reinterpret_cast<__m256i*>(lo), acc_lo);
    _mm256_store_si256(reinterpret_cast<__m256i*>(hi), acc_hi);
    uint64_t total = (lo[0] + lo[1] + lo[2] + lo[3]) + ((hi[0] + hi[1] + hi[2] + hi[3]) << 8u);
    for (; i < n; ++i) {
        total += p[i];
    }
    return total;
}

bool sum_u16_normalized_row_avx2(const uint16_t* p, int64_t n, double* out) {
    constexpr float scale = 255.0f / 65535.0f;
    constexpr double exact_limit = 2097152.0;
    const __m256 v_scale = _mm256_set1_ps(scale);
    __m256d acc0 = _mm256_setzero_pd();
    __m256d acc1 = _mm256_setzero_pd();
    int64_t i = 0;
    for (; i + 8 <= n; i += 8) {
        const __m256i vi = _mm256_cvtepu16_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(p + i)));
        const __m256 vf = _mm256_mul_ps(_mm256_cvtepi32_ps(vi), v_scale);
        acc0 = _mm256_add_pd(acc0, _mm256_cvtps_pd(_mm256_castps256_ps128(vf)));
        acc1 = _mm256_add_pd(acc1, _mm256_cvtps_pd(_mm256_extractf128_ps(vf, 1)));
    }
    alignas(32) double parts[4];
    _mm256_store_pd(parts, _mm256_add_pd(acc0, acc1));
    double total = (parts[0] + parts[1]) + (parts[2] + parts[3]);
    for (; i < n; ++i) {
        total += static_cast<double>(static_cast<float>(p[i]) * scale);
    }
    if (!(total < exact_limit)) {
        return false;
    }
    *out = total;
    return true;
}

void quantize_f32_to_u16_row_avx2(
    const float* sr, uint16_t* dr, int64_t elems, float scale_f32
) {
    const __m256 v_zero = _mm256_setzero_ps();
    const __m256 v_255 = _mm256_set1_ps(255.0f);
    const __m256 v_scale = _mm256_set1_ps(scale_f32);
    const __m256i v_32768 = _mm256_set1_epi32(32768);
    const __m256i v_xor = _mm256_set1_epi16(static_cast<short>(-32768));

    int64_t i = 0;
    for (; i + 8 <= elems; i += 8) {
        __m256 v = _mm256_loadu_ps(sr + i);
        v = _mm256_min_ps(_mm256_max_ps(v, v_zero), v_255);
        v = _mm256_mul_ps(v, v_scale);
        __m256i qi = _mm256_cvtps_epi32(v);
        qi = _mm256_sub_epi32(qi, v_32768);
        __m256i p16 = _mm256_packs_epi32(qi, qi);
        p16 = _mm256_permute4x64_epi64(p16, 0xD8);
        p16 = _mm256_xor_si256(p16, v_xor);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dr + i), _mm256_castsi256_si128(p16));
    }
    for (; i < elems; ++i) {
        const float s = sr[i];
        const float c = (s > 0.0f) ? (s < 255.0f ? s : 255.0f) : 0.0f;
        dr[i] = static_cast<uint16_t>(std::nearbyintf(c * scale_f32));
    }
}

void quantize_f32_to_u8_row_avx2(
    const float* sr, uint8_t* dr, int64_t elems
) {
    const __m256 v_zero = _mm256_setzero_ps();
    const __m256 v_255 = _mm256_set1_ps(255.0f);

    int64_t i = 0;
    for (; i + 8 <= elems; i += 8) {
        __m256 v = _mm256_loadu_ps(sr + i);
        v = _mm256_min_ps(_mm256_max_ps(v, v_zero), v_255);
        __m256i qi = _mm256_cvtps_epi32(v);
        __m256i p16 = _mm256_packs_epi32(qi, qi);
        p16 = _mm256_permute4x64_epi64(p16, 0xD8);
        __m128i lo = _mm256_castsi256_si128(p16);
        __m128i p8 = _mm_packus_epi16(lo, lo);
        _mm_storel_epi64(reinterpret_cast<__m128i*>(dr + i), p8);
    }
    for (; i < elems; ++i) {
        const float s = sr[i];
        const float c = (s > 0.0f) ? (s < 255.0f ? s : 255.0f) : 0.0f;
        dr[i] = static_cast<uint8_t>(std::nearbyintf(c));
    }
}

void exposure_gain_u16_row_avx2(
    const uint16_t* sr, uint16_t* dr, int64_t elems, float gain, float limit
) {
    const __m256 v_zero = _mm256_setzero_ps();
    const __m256 v_limit = _mm256_set1_ps(limit);
    const __m256 v_gain = _mm256_set1_ps(gain);
    const __m256i v_32768 = _mm256_set1_epi32(32768);
    const __m256i v_xor = _mm256_set1_epi16(static_cast<short>(-32768));

    int64_t i = 0;
    for (; i + 8 <= elems; i += 8) {
        const __m256i u = _mm256_cvtepu16_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(sr + i)));
        __m256 v = _mm256_mul_ps(_mm256_cvtepi32_ps(u), v_gain);
        v = _mm256_min_ps(_mm256_max_ps(v, v_zero), v_limit);
        // cvtps rounds to nearest even, matching the scalar nearbyintf tail
        // and the Python _exposure_lut tier.
        __m256i qi = _mm256_cvtps_epi32(v);
        qi = _mm256_sub_epi32(qi, v_32768);
        __m256i p16 = _mm256_packs_epi32(qi, qi);
        p16 = _mm256_permute4x64_epi64(p16, 0xD8);
        p16 = _mm256_xor_si256(p16, v_xor);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dr + i), _mm256_castsi256_si128(p16));
    }
    for (; i < elems; ++i) {
        const float v = std::clamp(static_cast<float>(sr[i]) * gain, 0.0f, limit);
        dr[i] = static_cast<uint16_t>(std::nearbyintf(v));
    }
}

void exposure_gain_u8_row_avx2(
    const uint8_t* sr, uint8_t* dr, int64_t elems, float gain, float limit
) {
    const __m256 v_zero = _mm256_setzero_ps();
    const __m256 v_limit = _mm256_set1_ps(limit);
    const __m256 v_gain = _mm256_set1_ps(gain);

    int64_t i = 0;
    for (; i + 8 <= elems; i += 8) {
        const __m256i u = _mm256_cvtepu8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(sr + i)));
        __m256 v = _mm256_mul_ps(_mm256_cvtepi32_ps(u), v_gain);
        v = _mm256_min_ps(_mm256_max_ps(v, v_zero), v_limit);
        __m256i qi = _mm256_cvtps_epi32(v);
        __m256i p16 = _mm256_packs_epi32(qi, qi);
        p16 = _mm256_permute4x64_epi64(p16, 0xD8);
        __m128i p8 = _mm_packus_epi16(_mm256_castsi256_si128(p16), _mm256_castsi256_si128(p16));
        _mm_storel_epi64(reinterpret_cast<__m128i*>(dr + i), p8);
    }
    for (; i < elems; ++i) {
        const float v = std::clamp(static_cast<float>(sr[i]) * gain, 0.0f, limit);
        dr[i] = static_cast<uint8_t>(std::nearbyintf(v));
    }
}

void exposure_gain_f32_row_avx2(
    const float* sr, float* dr, int64_t elems, float gain, float limit
) {
    const __m256 v_zero = _mm256_setzero_ps();
    const __m256 v_limit = _mm256_set1_ps(limit);
    const __m256 v_gain = _mm256_set1_ps(gain);

    int64_t i = 0;
    for (; i + 8 <= elems; i += 8) {
        __m256 v = _mm256_mul_ps(_mm256_loadu_ps(sr + i), v_gain);
        v = _mm256_min_ps(v_limit, _mm256_max_ps(v_zero, v));
        _mm256_storeu_ps(dr + i, v);
    }
    for (; i < elems; ++i) {
        dr[i] = std::clamp(sr[i] * gain, 0.0f, limit);
    }
}

void down2_row_u16_to_i32_avx2(
    const uint16_t* r0, const uint16_t* r1, int32_t* dst, int64_t full_w, int32_t scale
) {
    const __m256i v_mask16 = _mm256_set1_epi32(0x0000FFFF);
    const __m256i v_scale = _mm256_set1_epi32(scale);
    int64_t x = 0;
    for (; x + 8 <= full_w; x += 8) {
        const __m256i a = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(r0 + 2 * x));
        const __m256i b = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(r1 + 2 * x));
        const __m256i pa = _mm256_add_epi32(_mm256_and_si256(a, v_mask16), _mm256_srli_epi32(a, 16));
        const __m256i pb = _mm256_add_epi32(_mm256_and_si256(b, v_mask16), _mm256_srli_epi32(b, 16));
        const __m256i tot = _mm256_add_epi32(pa, pb);
        const __m256i out = _mm256_srai_epi32(_mm256_mullo_epi32(tot, v_scale), 2);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + x), out);
    }
    for (; x < full_w; ++x) {
        const int64_t left = 2 * x;
        const int32_t tot = static_cast<int32_t>(r0[left]) + static_cast<int32_t>(r0[left + 1])
                          + static_cast<int32_t>(r1[left]) + static_cast<int32_t>(r1[left + 1]);
        dst[x] = (tot * scale) >> 2;
    }
}

namespace {

inline __m256i rgb_sum_u8x8(const uint8_t* p) {
    const __m256i src = _mm256_inserti128_si256(
        _mm256_castsi128_si256(_mm_loadu_si128(reinterpret_cast<const __m128i*>(p))),
        _mm_loadu_si128(reinterpret_cast<const __m128i*>(p + 8)), 1);
    const __m256i quads = _mm256_shuffle_epi8(src, _mm256_setr_epi8(
        0, 1, 2, -1, 3, 4, 5, -1, 6, 7, 8, -1, 9, 10, 11, -1,
        4, 5, 6, -1, 7, 8, 9, -1, 10, 11, 12, -1, 13, 14, 15, -1));
    const __m256i pairs = _mm256_maddubs_epi16(quads, _mm256_set1_epi8(1));
    return _mm256_madd_epi16(pairs, _mm256_set1_epi16(1));
}

inline __m256i rgb_sum_u16x8(const uint16_t* p) {
    const __m256i lo = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p));
    const __m256i hi = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p + 8));
    const __m256i rg = _mm256_or_si256(
        _mm256_shuffle_epi8(lo, _mm256_setr_epi8(
            0, 1, 2, 3, 6, 7, 8, 9, 12, 13, 14, 15, -1, -1, -1, -1,
            8, 9, 10, 11, 14, 15, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1)),
        _mm256_shuffle_epi8(hi, _mm256_setr_epi8(
            -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, 2, 3, 4, 5,
            -1, -1, -1, -1, -1, -1, 0, 1, 4, 5, 6, 7, 10, 11, 12, 13)));
    const __m256i blue = _mm256_or_si256(
        _mm256_shuffle_epi8(lo, _mm256_setr_epi8(
            4, 5, -1, -1, 10, 11, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1,
            12, 13, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1)),
        _mm256_shuffle_epi8(hi, _mm256_setr_epi8(
            -1, -1, -1, -1, -1, -1, -1, -1, 0, 1, -1, -1, 6, 7, -1, -1,
            -1, -1, -1, -1, 2, 3, -1, -1, 8, 9, -1, -1, 14, 15, -1, -1)));
    const __m256i red_green = _mm256_add_epi32(
        _mm256_and_si256(rg, _mm256_set1_epi32(0xFFFF)), _mm256_srli_epi32(rg, 16));
    return _mm256_add_epi32(red_green, blue);
}

}

void gray_rgb_u8_row_avx2(
    const uint8_t* sr, uint16_t* dst16, int32_t* dst32, int64_t width,
    int32_t scale, bool depth_color, bool dst_is_u16
) {
    const __m256i v_magic = _mm256_set1_epi32(static_cast<int32_t>(0xAAAAAAABu));
    const __m256i v_scale = _mm256_set1_epi32(scale);
    const __m256i v_s32 = _mm256_set1_epi32(scale * 85);
    int64_t x = 0;
    for (; x + 8 <= width; x += 8) {
        const __m256i t = rgb_sum_u8x8(sr + x * 3);
        __m256i res;
        if (depth_color) {
            res = _mm256_srli_epi32(_mm256_mullo_epi32(t, v_s32), 8);
        } else {
            const __m256i q_ev = _mm256_srli_epi64(_mm256_mul_epu32(t, v_magic), 33);
            const __m256i t_od = _mm256_srli_epi64(t, 32);
            const __m256i q_od = _mm256_slli_epi64(_mm256_srli_epi64(_mm256_mul_epu32(t_od, v_magic), 33), 32);
            const __m256i q = _mm256_blend_epi32(q_ev, q_od, 0xAA);
            res = _mm256_mullo_epi32(q, v_scale);
        }
        if (dst_is_u16) {
            const __m256i low = _mm256_and_si256(res, _mm256_set1_epi32(0xFFFF));
            const __m256i p16 = _mm256_permute4x64_epi64(_mm256_packus_epi32(low, low), 0xD8);
            _mm_storeu_si128(reinterpret_cast<__m128i*>(dst16 + x), _mm256_castsi256_si128(p16));
        } else {
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst32 + x), res);
        }
    }
    for (; x < width; ++x) {
        const uint8_t* p = sr + x * 3;
        const uint32_t tot = static_cast<uint32_t>(p[0]) + p[1] + p[2];
        const uint32_t v = depth_color ? ((tot * static_cast<uint32_t>(scale * 85)) >> 8u)
                                       : ((tot / 3u) * static_cast<uint32_t>(scale));
        if (dst_is_u16) {
            dst16[x] = static_cast<uint16_t>(v);
        } else {
            dst32[x] = static_cast<int32_t>(v);
        }
    }
}

void gray_rgb_u16_row_avx2(
    const uint16_t* sr, uint16_t* dst16, int32_t* dst32, int64_t width,
    int32_t scale, bool depth_color, bool dst_is_u16
) {
    const __m256i v_magic = _mm256_set1_epi32(static_cast<int32_t>(0xAAAAAAABu));
    const __m256i v_scale = _mm256_set1_epi32(scale);
    const __m256i v_s32 = _mm256_set1_epi32(scale * 85);
    int64_t x = 0;
    for (; x + 8 <= width; x += 8) {
        const __m256i t = rgb_sum_u16x8(sr + x * 3);
        __m256i res;
        if (depth_color) {
            res = _mm256_srli_epi32(_mm256_mullo_epi32(t, v_s32), 8);
        } else {
            const __m256i q_ev = _mm256_srli_epi64(_mm256_mul_epu32(t, v_magic), 33);
            const __m256i t_od = _mm256_srli_epi64(t, 32);
            const __m256i q_od = _mm256_slli_epi64(_mm256_srli_epi64(_mm256_mul_epu32(t_od, v_magic), 33), 32);
            const __m256i q = _mm256_blend_epi32(q_ev, q_od, 0xAA);
            res = _mm256_mullo_epi32(q, v_scale);
        }
        if (dst_is_u16) {
            const __m256i low = _mm256_and_si256(res, _mm256_set1_epi32(0xFFFF));
            const __m256i p16 = _mm256_permute4x64_epi64(_mm256_packus_epi32(low, low), 0xD8);
            _mm_storeu_si128(reinterpret_cast<__m128i*>(dst16 + x), _mm256_castsi256_si128(p16));
        } else {
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst32 + x), res);
        }
    }
    for (; x < width; ++x) {
        const uint16_t* p = sr + x * 3;
        const uint32_t tot = static_cast<uint32_t>(p[0]) + p[1] + p[2];
        const uint32_t v = depth_color ? ((tot * static_cast<uint32_t>(scale * 85)) >> 8u)
                                       : ((tot / 3u) * static_cast<uint32_t>(scale));
        if (dst_is_u16) {
            dst16[x] = static_cast<uint16_t>(v);
        } else {
            dst32[x] = static_cast<int32_t>(v);
        }
    }
}

namespace {
template <typename SrcT, typename DstT>
void merge_recip_row_impl(
    const uint16_t* drow, const SrcT* irow, DstT* arow, int64_t width,
    int64_t is1, int64_t is2, int64_t as1, int64_t as2,
    int32_t base32, int32_t step32, uint64_t recip48, int32_t s32
) {
    const int32_t neg_step = -step32;
    const __m256i v_base = _mm256_set1_epi32(base32);
    const __m256i v_step = _mm256_set1_epi32(step32);
    const __m256i v_nstep = _mm256_set1_epi32(neg_step);
    const bool packed3 = (is1 == 3 && is2 == 1 && as1 == 3 && as2 == 1);

    int64_t x = 0;
    while (x < width) {
        if (x + 16 <= width) {
            const __m128i r0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(drow + x));
            const __m128i r1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(drow + x + 8));
            const __m256i d0 = _mm256_sub_epi32(_mm256_cvtepu16_epi32(r0), v_base);
            const __m256i d1 = _mm256_sub_epi32(_mm256_cvtepu16_epi32(r1), v_base);
            const __m256i a0 = _mm256_andnot_si256(_mm256_cmpgt_epi32(d0, v_step), _mm256_cmpgt_epi32(d0, v_nstep));
            const __m256i a1 = _mm256_andnot_si256(_mm256_cmpgt_epi32(d1, v_step), _mm256_cmpgt_epi32(d1, v_nstep));
            const __m256i any = _mm256_or_si256(a0, a1);
            if (_mm256_testz_si256(any, any)) {
                x += 16;
                continue;
            }
        }
        const int64_t x_end = (x + 16 <= width) ? (x + 16) : width;
        for (; x < x_end; ++x) {
            const int32_t delta = static_cast<int32_t>(drow[x]) - base32;
            if (delta >= 0) {
                if (delta <= step32) {
                    const SrcT* sp = irow + x * is1;
                    DstT* dp = arow + x * as1;
                    if (packed3) {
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
                    if (packed3) {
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

template <typename SrcT, typename DstT>
int select_a_no_bg_row_impl(
    int32_t* b_row, const int32_t* response, int64_t width,
    const SrcT* irow, DstT* orow, int64_t is1, int64_t is2, int64_t os1, int64_t os2,
    int64_t scale, int state, int64_t max_response, int sharp_state, int saturated_state
) {
    int64_t x = 0;
    while (x < width) {
        if (state != saturated_state && x + 8 <= width) {
            const __m256i r = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(response + x));
            const __m256i b = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b_row + x));
            if (_mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpgt_epi32(r, b))) == 0) {
                x += 8;
                continue;
            }
        }
        const int64_t x_end = (state != saturated_state && x + 8 <= width) ? (x + 8) : width;
        for (; x < x_end; ++x) {
            const int64_t prev = b_row[x];
            if (prev == max_response) {
                continue;
            }
            int64_t sc = response[x];
            if (sc >= max_response) {
                sc = max_response;
            } else if (state == saturated_state) {
                state = sharp_state;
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
    }
    return state;
}
}

void merge_recip_packed_row_avx2(
    const uint16_t* drow, const void* irow, bool src_u8,
    void* arow, bool dst_u16, int64_t width,
    int64_t is1, int64_t is2, int64_t as1, int64_t as2,
    int32_t base32, int32_t step32, uint64_t recip48, int32_t s32
) {
    if (src_u8 && dst_u16) {
        merge_recip_row_impl<uint8_t, uint16_t>(
            drow, static_cast<const uint8_t*>(irow), static_cast<uint16_t*>(arow),
            width, is1, is2, as1, as2, base32, step32, recip48, s32);
    } else if (src_u8 && !dst_u16) {
        merge_recip_row_impl<uint8_t, int32_t>(
            drow, static_cast<const uint8_t*>(irow), static_cast<int32_t*>(arow),
            width, is1, is2, as1, as2, base32, step32, recip48, s32);
    } else if (!src_u8 && dst_u16) {
        merge_recip_row_impl<uint16_t, uint16_t>(
            drow, static_cast<const uint16_t*>(irow), static_cast<uint16_t*>(arow),
            width, is1, is2, as1, as2, base32, step32, recip48, s32);
    } else {
        merge_recip_row_impl<uint16_t, int32_t>(
            drow, static_cast<const uint16_t*>(irow), static_cast<int32_t*>(arow),
            width, is1, is2, as1, as2, base32, step32, recip48, s32);
    }
}

int select_a_no_bg_packed_row_avx2(
    int32_t* b_row, const int32_t* response, int64_t width,
    const void* irow, bool src_u8, void* orow, bool dst_u16,
    int64_t is1, int64_t is2, int64_t os1, int64_t os2,
    int64_t scale, int state, int64_t max_response, int sharp_state, int saturated_state
) {
    if (src_u8 && dst_u16) {
        return select_a_no_bg_row_impl<uint8_t, uint16_t>(
            b_row, response, width, static_cast<const uint8_t*>(irow), static_cast<uint16_t*>(orow),
            is1, is2, os1, os2, scale, state, max_response, sharp_state, saturated_state);
    }
    if (src_u8 && !dst_u16) {
        return select_a_no_bg_row_impl<uint8_t, int32_t>(
            b_row, response, width, static_cast<const uint8_t*>(irow), static_cast<int32_t*>(orow),
            is1, is2, os1, os2, scale, state, max_response, sharp_state, saturated_state);
    }
    if (!src_u8 && dst_u16) {
        return select_a_no_bg_row_impl<uint16_t, uint16_t>(
            b_row, response, width, static_cast<const uint16_t*>(irow), static_cast<uint16_t*>(orow),
            is1, is2, os1, os2, scale, state, max_response, sharp_state, saturated_state);
    }
    return select_a_no_bg_row_impl<uint16_t, int32_t>(
        b_row, response, width, static_cast<const uint16_t*>(irow), static_cast<int32_t*>(orow),
        is1, is2, os1, os2, scale, state, max_response, sharp_state, saturated_state);
}

void tile_accumulate_f32_1c_row_avx2(
    const float* tr, const float* wr, float* ar, float* war, int64_t fw
) {
    int64_t dx = 0;
    for (; dx + 8 <= fw; dx += 8) {
        const __m256 w = _mm256_loadu_ps(wr + dx);
        const __m256 wa = _mm256_loadu_ps(war + dx);
        const __m256 t = _mm256_loadu_ps(tr + dx);
        const __m256 a = _mm256_loadu_ps(ar + dx);
        _mm256_storeu_ps(war + dx, _mm256_add_ps(wa, w));
        _mm256_storeu_ps(ar + dx, _mm256_add_ps(a, _mm256_mul_ps(t, w)));
    }
    for (; dx < fw; ++dx) {
        const float w = wr[dx];
        war[dx] += w;
        ar[dx] += tr[dx] * w;
    }
}

void tile_finalize_3c_row_avx2(
    const float* ar, const float* war, uint8_t* u8_dr, float* f32_dr,
    int64_t width, int64_t channels, bool out_u8
) {
    const __m256 v_zero = _mm256_setzero_ps();
    const __m256 v_one = _mm256_set1_ps(1.0f);
    const __m256 v_255 = _mm256_set1_ps(255.0f);
    if (channels == 1) {
        int64_t x = 0;
        for (; x + 8 <= width; x += 8) {
            const __m256 w = _mm256_loadu_ps(war + x);
            const __m256 den = _mm256_blendv_ps(w, v_one, _mm256_cmp_ps(w, v_zero, _CMP_EQ_OQ));
            const __m256 raw = _mm256_div_ps(_mm256_loadu_ps(ar + x), den);
            const __m256 v = _mm256_min_ps(_mm256_max_ps(raw, v_zero), v_255);
            if (out_u8) {
                const __m256i qi = _mm256_cvtps_epi32(v);
                const __m256i p16 = _mm256_permute4x64_epi64(_mm256_packs_epi32(qi, qi), 0xD8);
                const __m128i p8 = _mm_packus_epi16(_mm256_castsi256_si128(p16), _mm256_castsi256_si128(p16));
                _mm_storel_epi64(reinterpret_cast<__m128i*>(u8_dr + x), p8);
            } else {
                _mm256_storeu_ps(f32_dr + x, v);
            }
        }
        for (; x < width; ++x) {
            const float w = war[x];
            const float raw = ar[x] / ((w == 0.0f) ? 1.0f : w);
            const float val = (raw > 0.0f) ? (raw < 255.0f ? raw : 255.0f) : 0.0f;
            if (out_u8) {
                u8_dr[x] = static_cast<uint8_t>(std::nearbyintf(val));
            } else {
                f32_dr[x] = val;
            }
        }
        return;
    }

    int64_t x = 0;
    alignas(32) float d_buf[24];
    if (channels == 3) {
        for (; x + 8 <= width; x += 8) {
            for (int k = 0; k < 8; ++k) {
                const float w = war[x + k];
                const float d = (w == 0.0f) ? 1.0f : w;
                d_buf[k * 3] = d;
                d_buf[k * 3 + 1] = d;
                d_buf[k * 3 + 2] = d;
            }
            const int64_t off = x * 3;
            for (int blk = 0; blk < 3; ++blk) {
                const int64_t b = off + blk * 8;
                const __m256 raw = _mm256_div_ps(_mm256_loadu_ps(ar + b), _mm256_load_ps(d_buf + blk * 8));
                const __m256 v = _mm256_min_ps(_mm256_max_ps(raw, v_zero), v_255);
                if (out_u8) {
                    const __m256i qi = _mm256_cvtps_epi32(v);
                    const __m256i p16 = _mm256_permute4x64_epi64(_mm256_packs_epi32(qi, qi), 0xD8);
                    const __m128i p8 = _mm_packus_epi16(_mm256_castsi256_si128(p16), _mm256_castsi256_si128(p16));
                    _mm_storel_epi64(reinterpret_cast<__m128i*>(u8_dr + b), p8);
                } else {
                    _mm256_storeu_ps(f32_dr + b, v);
                }
            }
        }
    }
    for (; x < width; ++x) {
        const float w = war[x];
        const float denom = (w == 0.0f) ? 1.0f : w;
        const int64_t off = x * channels;
        for (int64_t c = 0; c < channels; ++c) {
            const float raw = ar[off + c] / denom;
            const float val = (raw > 0.0f) ? (raw < 255.0f ? raw : 255.0f) : 0.0f;
            if (out_u8) {
                u8_dr[off + c] = static_cast<uint8_t>(std::nearbyintf(val));
            } else {
                f32_dr[off + c] = val;
            }
        }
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

inline void store_u32x8_as_u16(__m256i v, uint16_t* dst) {
    const __m256i p = _mm256_permute4x64_epi64(_mm256_packus_epi32(v, v), 0xD8);
    _mm_storeu_si128(reinterpret_cast<__m128i*>(dst), _mm256_castsi256_si128(p));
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

namespace {

constexpr std::array<uint32_t, 101> make_activity_recip_u32() {
    std::array<uint32_t, 101> arr{};
    for (int i = 0; i < 101; ++i) {
        const uint64_t d = static_cast<uint64_t>(10 + i);
        arr[static_cast<size_t>(i)] = static_cast<uint32_t>(((uint64_t{1} << 32) + d - 1u) / d);
    }
    return arr;
}

constexpr std::array<uint32_t, 101> kActivityRecipU32 = make_activity_recip_u32();

// min(65535, 110 * |v - m| / (10 + 100 * max(v, m) / 65535)), integer division.
// The scalar kernel multiplies by a rounded-up 2^32 reciprocal from a table,
// which equals the floor quotient for these operand ranges (numerator below
// 2^23, divisor 10..110). A float division is at most one above that quotient,
// so a single exact compare restores it without a table gather, which is slow
// on processors that mitigate gather data sampling.
inline __m256i normalized_diff_8_avx2(__m256i v_val, __m256i v_mean) {
    const __m256i vmax = _mm256_max_epu32(v_val, v_mean);
    const __m256i v100 = _mm256_mullo_epi32(vmax, _mm256_set1_epi32(100));
    const __m256i denom = _mm256_srli_epi32(
        _mm256_add_epi32(_mm256_add_epi32(v100, _mm256_set1_epi32(1)), _mm256_srli_epi32(v100, 16)), 16);
    const __m256 vd = _mm256_cvtepi32_ps(_mm256_add_epi32(denom, _mm256_set1_epi32(10)));
    const __m256i vdiff = _mm256_abs_epi32(_mm256_sub_epi32(v_val, v_mean));
    const __m256 vn = _mm256_cvtepi32_ps(_mm256_mullo_epi32(vdiff, _mm256_set1_epi32(110)));
    const __m256 q = _mm256_floor_ps(_mm256_div_ps(vn, vd));
    const __m256i over = _mm256_castps_si256(_mm256_cmp_ps(_mm256_mul_ps(q, vd), vn, _CMP_GT_OQ));
    const __m256i res = _mm256_add_epi32(_mm256_cvttps_epi32(q), over);
    return _mm256_min_epu32(res, _mm256_set1_epi32(65535));
}

}

#if !defined(_MSC_VER)
__attribute__((target("fma")))
#endif
void resample_u16_vert_acc_row_avx2_fma(
    const uint16_t* sline, float* row_buf, int64_t sw, float wval
) {
    const __m256 vw = _mm256_set1_ps(wval);
    int64_t x = 0;
    for (; x + 8 <= sw; x += 8) {
        const __m256 vs = _mm256_cvtepi32_ps(
            _mm256_cvtepu16_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(sline + x))));
        const __m256 acc = _mm256_loadu_ps(row_buf + x);
        _mm256_storeu_ps(row_buf + x, _mm256_fmadd_ps(vw, vs, acc));
    }
    for (; x < sw; ++x) {
        row_buf[x] = std::fmaf(wval, static_cast<float>(sline[x]), row_buf[x]);
    }
}

#if !defined(_MSC_VER)
__attribute__((target("fma")))
#endif
void resample_u16_horiz_rep_row_avx2_fma(
    const float* row_buf, float* sums_buf, uint16_t* orow,
    int64_t first, int64_t nrep,
    const int32_t* h_idx_first, const float* h_w_first,
    int64_t h_taps, int64_t hi_sy, int64_t hw_sy
) {
    (void)sums_buf;
    (void)hi_sy;
    (void)hw_sy;
    const __m256 v_half = _mm256_set1_ps(0.5f);
    const __m256 v_zero = _mm256_setzero_ps();
    const __m256 v_max = _mm256_set1_ps(65535.0f);
    uint16_t* dst = orow + first;
    int64_t x = 0;
    for (; x + 8 <= nrep; x += 8) {
        __m256 acc = v_zero;
        for (int64_t tap = 0; tap < h_taps; tap += 2) {
            const __m256 v_even = _mm256_set1_ps(h_w_first[tap]);
            const __m256 v_odd = _mm256_set1_ps(h_w_first[tap + 1]);
            const float* line = row_buf + h_idx_first[tap] + 2 * x;
            const __m256 a = _mm256_loadu_ps(line);
            const __m256 b = _mm256_loadu_ps(line + 8);
            const __m256 even_v = _mm256_castsi256_ps(_mm256_permute4x64_epi64(
                _mm256_castps_si256(_mm256_shuffle_ps(a, b, 0x88)), 0xD8));
            const __m256 odd_v = _mm256_castsi256_ps(_mm256_permute4x64_epi64(
                _mm256_castps_si256(_mm256_shuffle_ps(a, b, 0xDD)), 0xD8));
            acc = _mm256_fmadd_ps(v_odd, odd_v, _mm256_fmadd_ps(v_even, even_v, acc));
        }
        const __m256 r = _mm256_add_ps(acc, v_half);
        __m256 c = _mm256_blendv_ps(r, v_zero, _mm256_cmp_ps(r, v_zero, _CMP_LE_OQ));
        c = _mm256_blendv_ps(c, v_max, _mm256_cmp_ps(c, v_max, _CMP_GE_OQ));
        store_u32x8_as_u16(_mm256_cvttps_epi32(c), dst + x);
    }
    for (; x < nrep; ++x) {
        float acc = 0.0f;
        for (int64_t tap = 0; tap < h_taps; tap += 2) {
            const float* line = row_buf + h_idx_first[tap];
            acc = std::fmaf(
                h_w_first[tap + 1], line[2 * x + 1],
                std::fmaf(h_w_first[tap], line[2 * x], acc));
        }
        const float rounded = acc + 0.5f;
        if (rounded <= 0.0f) {
            dst[x] = 0;
        } else if (rounded >= 65535.0f) {
            dst[x] = 65535;
        } else {
            dst[x] = static_cast<uint16_t>(static_cast<int32_t>(rounded));
        }
    }
}

#if !defined(_MSC_VER)
__attribute__((target("fma")))
#endif
void resample_u16_horiz_2tap_row_avx2_fma(
    const float* row_buf, uint16_t* orow, int64_t ow,
    const int32_t* h_idx, int64_t hi_sy,
    const float* h_w, int64_t hw_sy
) {
    const __m256 v_half = _mm256_set1_ps(0.5f);
    const __m256 v_zero = _mm256_setzero_ps();
    const __m256 v_max = _mm256_set1_ps(65535.0f);
    int64_t x = 0;
    if (hi_sy == 2 && hw_sy == 2) {
        alignas(32) float r0[8], r1[8];
        for (; x + 8 <= ow; x += 8) {
            const int32_t* ip = h_idx + 2 * x;
            for (int k = 0; k < 8; ++k) {
                r0[k] = row_buf[ip[2 * k]];
                r1[k] = row_buf[ip[2 * k + 1]];
            }
            const __m256 wa = _mm256_loadu_ps(h_w + 2 * x);
            const __m256 wb = _mm256_loadu_ps(h_w + 2 * x + 8);
            const __m256 vw0 = _mm256_castsi256_ps(_mm256_permute4x64_epi64(
                _mm256_castps_si256(_mm256_shuffle_ps(wa, wb, 0x88)), 0xD8));
            const __m256 vw1 = _mm256_castsi256_ps(_mm256_permute4x64_epi64(
                _mm256_castps_si256(_mm256_shuffle_ps(wa, wb, 0xDD)), 0xD8));
            const __m256 vr0 = _mm256_load_ps(r0);
            const __m256 vr1 = _mm256_load_ps(r1);
            const __m256 acc = _mm256_fmadd_ps(vw1, vr1, _mm256_fmadd_ps(vw0, vr0, v_zero));
            const __m256 r = _mm256_add_ps(acc, v_half);
            __m256 c = _mm256_blendv_ps(r, v_zero, _mm256_cmp_ps(r, v_zero, _CMP_LE_OQ));
            c = _mm256_blendv_ps(c, v_max, _mm256_cmp_ps(c, v_max, _CMP_GE_OQ));
            store_u32x8_as_u16(_mm256_cvttps_epi32(c), orow + x);
        }
    }
    for (; x < ow; ++x) {
        const int32_t* hi = h_idx + x * hi_sy;
        const float* hw = h_w + x * hw_sy;
        const float acc = std::fmaf(hw[1], row_buf[hi[1]], std::fmaf(hw[0], row_buf[hi[0]], 0.0f));
        const float rounded = acc + 0.5f;
        if (rounded <= 0.0f) {
            orow[x] = 0;
        } else if (rounded >= 65535.0f) {
            orow[x] = 65535;
        } else {
            orow[x] = static_cast<uint16_t>(static_cast<int32_t>(rounded));
        }
    }
}

void guide_row_u16_avx2(uint16_t* br, const float* lut, int64_t w) {
    constexpr float kRatio = 4095.0f / 65535.0f;
    const __m256 v_ratio = _mm256_set1_ps(kRatio);
    const __m256 v_one = _mm256_set1_ps(1.0f);
    const __m256 v_zero = _mm256_setzero_ps();
    const __m256 v_max = _mm256_set1_ps(65535.0f);
    const __m256i vi_zero = _mm256_setzero_si256();
    const __m256i vi_4094 = _mm256_set1_epi32(4094);
    alignas(32) int32_t idx_buf[8];
    alignas(32) float l0_buf[8], l1_buf[8];
    int64_t x = 0;
    for (; x + 8 <= w; x += 8) {
        const __m256 vb = _mm256_cvtepi32_ps(
            _mm256_cvtepu16_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(br + x))));
        const __m256 pos = _mm256_mul_ps(vb, v_ratio);
        const __m256i idx = _mm256_min_epi32(_mm256_max_epi32(_mm256_cvttps_epi32(pos), vi_zero), vi_4094);
        const __m256 frac = _mm256_sub_ps(pos, _mm256_cvtepi32_ps(idx));
        _mm256_store_si256(reinterpret_cast<__m256i*>(idx_buf), idx);
        for (int k = 0; k < 8; ++k) {
            const int32_t ii = idx_buf[k];
            l0_buf[k] = lut[ii];
            l1_buf[k] = lut[ii + 1];
        }
        const __m256 l0 = _mm256_load_ps(l0_buf);
        const __m256 l1 = _mm256_load_ps(l1_buf);
        const __m256 val = _mm256_add_ps(
            _mm256_mul_ps(l0, _mm256_sub_ps(v_one, frac)),
            _mm256_mul_ps(l1, frac));
        __m256 clamped = _mm256_blendv_ps(val, v_zero, _mm256_cmp_ps(val, v_zero, _CMP_LE_OQ));
        clamped = _mm256_blendv_ps(clamped, v_max, _mm256_cmp_ps(clamped, v_max, _CMP_GE_OQ));
        store_u32x8_as_u16(_mm256_cvttps_epi32(clamped), br + x);
    }
    for (; x < w; ++x) {
        const float pos = static_cast<float>(br[x]) * kRatio;
        const int32_t idx = std::clamp<int32_t>(static_cast<int32_t>(pos), 0, 4094);
        const float frac = pos - static_cast<float>(idx);
        const float val = lut[idx] * (1.0f - frac) + lut[idx + 1] * frac;
        br[x] = static_cast<uint16_t>(std::clamp<int64_t>(static_cast<int64_t>(val), 0, 65535));
    }
}

void activity_row_u16_avx2(
    const uint16_t* gr, const uint16_t* fr, uint16_t* orow, int64_t w
) {
    int64_t x = 0;
    for (; x + 8 <= w; x += 8) {
        const __m256i vg = _mm256_cvtepu16_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(gr + x)));
        const __m256i vf = _mm256_cvtepu16_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(fr + x)));
        store_u32x8_as_u16(normalized_diff_8_avx2(vg, vf), orow + x);
    }
    for (; x < w; ++x) {
        const int64_t value = gr[x];
        const int64_t mean = fr[x];
        const int64_t maximum = value > mean ? value : mean;
        const int64_t denom = (maximum * 100LL * int64_t{0x80008001LL}) >> 47;
        const int64_t num = 110LL * std::abs(value - mean);
        const int64_t res = (num * static_cast<int64_t>(kActivityRecipU32[static_cast<size_t>(denom)])) >> 32;
        orow[x] = static_cast<uint16_t>(res < 65535LL ? res : 65535LL);
    }
}

void detail_row_u16_avx2(
    const uint16_t* r0, const uint16_t* r1, uint16_t* orow, int64_t full_w
) {
    const __m256i m16 = _mm256_set1_epi32(0xFFFF);
    int64_t x = 0;
    for (; x + 8 <= full_w; x += 8) {
        const __m256i p0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(r0 + 2 * x));
        const __m256i p1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(r1 + 2 * x));
        const __m256i va = _mm256_and_si256(p0, m16);
        const __m256i vb = _mm256_srli_epi32(p0, 16);
        const __m256i vc = _mm256_and_si256(p1, m16);
        const __m256i vd = _mm256_srli_epi32(p1, 16);
        const __m256i sum = _mm256_add_epi32(_mm256_add_epi32(va, vb), _mm256_add_epi32(vc, vd));
        const __m256i vmean = _mm256_srli_epi32(sum, 2);
        const __m256i ea = normalized_diff_8_avx2(va, vmean);
        const __m256i eb = normalized_diff_8_avx2(vb, vmean);
        const __m256i ec = normalized_diff_8_avx2(vc, vmean);
        const __m256i ed = normalized_diff_8_avx2(vd, vmean);
        const __m256i etot = _mm256_add_epi32(_mm256_add_epi32(ea, eb), _mm256_add_epi32(ec, ed));
        store_u32x8_as_u16(_mm256_srli_epi32(etot, 2), orow + x);
    }
    for (; x < full_w; ++x) {
        const int64_t x0 = 2 * x;
        const int64_t a = r0[x0], b = r0[x0 + 1], c = r1[x0], d = r1[x0 + 1];
        const int64_t mean = (a + b + c + d) >> 2;
        auto ndiff = [mean](int64_t v) -> int64_t {
            const int64_t maximum = v > mean ? v : mean;
            const int64_t denom = (maximum * 100LL * int64_t{0x80008001LL}) >> 47;
            const int64_t num = 110LL * std::abs(v - mean);
            const int64_t res = (num * static_cast<int64_t>(kActivityRecipU32[static_cast<size_t>(denom)])) >> 32;
            return res < 65535LL ? res : 65535LL;
        };
        orow[x] = static_cast<uint16_t>((ndiff(a) + ndiff(b) + ndiff(c) + ndiff(d)) >> 2);
    }
}

void select_activity_row_u16_avx2(
    const uint16_t* ar, uint16_t* br, uint16_t* dr, uint16_t* vr,
    int64_t w, uint16_t code, uint32_t reciprocal_u32
) {
    const __m256i all_ones = _mm256_set1_epi32(-1);
    const __m256i v_code = _mm256_set1_epi16(static_cast<int16_t>(code));
    const __m256i v_recip = _mm256_set1_epi32(static_cast<int32_t>(reciprocal_u32));
    int64_t x = 0;
    for (; x + 16 <= w; x += 16) {
        const __m256i va = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ar + x));
        if (vr != nullptr) {
            const __m256i lo32 = _mm256_cvtepu16_epi32(_mm256_castsi256_si128(va));
            const __m256i hi32 = _mm256_cvtepu16_epi32(_mm256_extracti128_si256(va, 1));
            auto mul_r = [&](__m256i v) -> __m256i {
                const __m256i qe = _mm256_srli_epi64(_mm256_mul_epu32(v, v_recip), 32);
                const __m256i qo = _mm256_mul_epu32(_mm256_srli_epi64(v, 32), v_recip);
                return _mm256_blend_epi32(qe, qo, 0xAA);
            };
            const __m256i add16 = _mm256_permute4x64_epi64(
                _mm256_packus_epi32(mul_r(lo32), mul_r(hi32)), 0xD8);
            const __m256i prev_v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(vr + x));
            _mm256_storeu_si256(
                reinterpret_cast<__m256i*>(vr + x), _mm256_add_epi16(prev_v, add16));
        }
        const __m256i vb = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(br + x));
        const __m256i le_b = _mm256_cmpeq_epi16(_mm256_max_epu16(va, vb), vb);
        if (!_mm256_testc_si256(le_b, all_ones)) {
            const __m256i vd = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(dr + x));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(br + x), _mm256_blendv_epi8(va, vb, le_b));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dr + x), _mm256_blendv_epi8(v_code, vd, le_b));
        }
    }
    for (; x < w; ++x) {
        const uint16_t val = ar[x];
        if (vr != nullptr) {
            vr[x] = static_cast<uint16_t>(
                vr[x] + ((static_cast<uint64_t>(val) * reciprocal_u32) >> 32u));
        }
        if (val > br[x]) {
            br[x] = val;
            dr[x] = code;
        }
    }
}

void select_detail_row_u16_avx2(
    const uint16_t* ar, uint16_t* br, uint16_t* sr, uint16_t* wr,
    int64_t w, uint16_t code
) {
    const __m256i all_ones = _mm256_set1_epi32(-1);
    const __m256i v_code = _mm256_set1_epi16(static_cast<int16_t>(code));
    int64_t x = 0;
    for (; x + 16 <= w; x += 16) {
        const __m256i va = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ar + x));
        const __m256i vs = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sr + x));
        const __m256i max_s = _mm256_max_epu16(va, vs);
        const __m256i vb = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(br + x));
        const __m256i le_b = _mm256_cmpeq_epi16(_mm256_max_epu16(va, vb), vb);
        if (_mm256_testc_si256(le_b, all_ones)) {
            const __m256i le_s = _mm256_cmpeq_epi16(max_s, vs);
            if (!_mm256_testc_si256(le_s, all_ones)) {
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(sr + x), max_s);
            }
            continue;
        }
        const __m256i vw = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(wr + x));
        const __m256i new_sr = _mm256_blendv_epi8(vb, max_s, le_b);
        const __m256i new_br = _mm256_blendv_epi8(va, vb, le_b);
        const __m256i new_wr = _mm256_blendv_epi8(v_code, vw, le_b);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(sr + x), new_sr);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(br + x), new_br);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(wr + x), new_wr);
    }
    for (; x < w; ++x) {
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

void output_u16_to_u8_row_avx2(
    const uint16_t* cr, uint8_t* orow, int64_t elems, bool e37
) {
    const __m256i v_one = _mm256_set1_epi16(1);
    int64_t x = 0;
    for (; x + 16 <= elems; x += 16) {
        __m256i v = _mm256_srli_epi16(
            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(cr + x)), 8);
        if (e37) {
            v = _mm256_subs_epu16(v, v_one);
        }
        const __m256i p = _mm256_permute4x64_epi64(_mm256_packus_epi16(v, v), 0xD8);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(orow + x), _mm256_castsi256_si128(p));
    }
    for (; x < elems; ++x) {
        uint16_t v = cr[x] >> 8u;
        if (e37 && v > 0) {
            v -= 1;
        }
        orow[x] = static_cast<uint8_t>(v);
    }
}

void output_u16_to_f32_row_avx2(
    const uint16_t* cr, float* orow, int64_t elems, float factor
) {
    const __m256 v_fac = _mm256_set1_ps(factor);
    int64_t x = 0;
    for (; x + 8 <= elems; x += 8) {
        const __m256 vf = _mm256_cvtepi32_ps(
            _mm256_cvtepu16_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(cr + x))));
        _mm256_storeu_ps(orow + x, _mm256_mul_ps(vf, v_fac));
    }
    for (; x < elems; ++x) {
        orow[x] = static_cast<float>(cr[x]) * factor;
    }
}

void tile_accumulate_3c_row_avx2(
    const void* tr, int src_kind, const float* wr,
    float* ar, float* war, int64_t fw
) {
    const __m256i perm0 = _mm256_setr_epi32(0, 0, 0, 1, 1, 1, 2, 2);
    const __m256i perm1 = _mm256_setr_epi32(2, 3, 3, 3, 4, 4, 4, 5);
    const __m256i perm2 = _mm256_setr_epi32(5, 5, 6, 6, 6, 7, 7, 7);
    int64_t dx = 0;
    for (; dx + 8 <= fw; dx += 8) {
        const __m256 w = _mm256_loadu_ps(wr + dx);
        _mm256_storeu_ps(war + dx, _mm256_add_ps(_mm256_loadu_ps(war + dx), w));
        const __m256 w_blk0 = _mm256_permutevar8x32_ps(w, perm0);
        const __m256 w_blk1 = _mm256_permutevar8x32_ps(w, perm1);
        const __m256 w_blk2 = _mm256_permutevar8x32_ps(w, perm2);

        __m256 t0, t1, t2;
        if (src_kind == 0) {
            const float* src = static_cast<const float*>(tr) + dx * 3;
            t0 = _mm256_loadu_ps(src);
            t1 = _mm256_loadu_ps(src + 8);
            t2 = _mm256_loadu_ps(src + 16);
        } else if (src_kind == 1) {
            const uint8_t* src = static_cast<const uint8_t*>(tr) + dx * 3;
            const __m128i b01 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src));
            const __m128i b2 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(src + 16));
            t0 = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(b01));
            t1 = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(b01, 8)));
            t2 = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(b2));
        } else {
            const uint16_t* src = static_cast<const uint16_t*>(tr) + dx * 3;
            t0 = _mm256_cvtepi32_ps(_mm256_cvtepu16_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(src))));
            t1 = _mm256_cvtepi32_ps(_mm256_cvtepu16_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(src + 8))));
            t2 = _mm256_cvtepi32_ps(_mm256_cvtepu16_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(src + 16))));
        }

        float* dst = ar + dx * 3;
        _mm256_storeu_ps(dst, _mm256_add_ps(_mm256_loadu_ps(dst), _mm256_mul_ps(t0, w_blk0)));
        _mm256_storeu_ps(dst + 8, _mm256_add_ps(_mm256_loadu_ps(dst + 8), _mm256_mul_ps(t1, w_blk1)));
        _mm256_storeu_ps(dst + 16, _mm256_add_ps(_mm256_loadu_ps(dst + 16), _mm256_mul_ps(t2, w_blk2)));
    }
    for (; dx < fw; ++dx) {
        const float w = wr[dx];
        war[dx] += w;
        const int64_t o = dx * 3;
        if (src_kind == 0) {
            const float* src = static_cast<const float*>(tr) + o;
            ar[o] += src[0] * w;
            ar[o + 1] += src[1] * w;
            ar[o + 2] += src[2] * w;
        } else if (src_kind == 1) {
            const uint8_t* src = static_cast<const uint8_t*>(tr) + o;
            ar[o] += static_cast<float>(src[0]) * w;
            ar[o + 1] += static_cast<float>(src[1]) * w;
            ar[o + 2] += static_cast<float>(src[2]) * w;
        } else {
            const uint16_t* src = static_cast<const uint16_t*>(tr) + o;
            ar[o] += static_cast<float>(src[0]) * w;
            ar[o + 1] += static_cast<float>(src[1]) * w;
            ar[o + 2] += static_cast<float>(src[2]) * w;
        }
    }
}

namespace {

inline double hsum_pd4(__m256d v) {
    const __m128d lo = _mm256_castpd256_pd128(v);
    const __m128d hi = _mm256_extractf128_pd(v, 1);
    const __m128d s = _mm_add_pd(lo, hi);
    return _mm_cvtsd_f64(_mm_hadd_pd(s, s));
}

template <int P>
inline void ecc_prepare_level_row_impl(
    const float* rm1, const float* r0, const float* rp1,
    int x0, int rw, double cx, double inv_s, double mean_t, double g_scale, double v,
    bool sample_h_row, bool stride2,
    float* dst_t0, float* dst_gx, float* dst_gy,
    double& norm_T2, double* js, double* tv, double* H_tri
) {
    const __m256d v_mean = _mm256_set1_pd(mean_t);
    const __m256d v_gs = _mm256_set1_pd(g_scale);
    const __m256d v_two = _mm256_set1_pd(2.0);
    const __m256d v_vv = _mm256_set1_pd(v);
    const __m256d v_cx = _mm256_set1_pd(cx);
    const __m256d v_invs = _mm256_set1_pd(inv_s);
    const __m256d v_step = _mm256_set1_pd(4.0);
    __m256d vx = _mm256_setr_pd(
        static_cast<double>(x0), static_cast<double>(x0 + 1),
        static_cast<double>(x0 + 2), static_cast<double>(x0 + 3));

    __m256d v_norm = _mm256_setzero_pd();
    __m256d v_js[P];
    __m256d v_tv[P];
    for (int r = 0; r < P; ++r) {
        v_js[r] = _mm256_setzero_pd();
        v_tv[r] = _mm256_setzero_pd();
    }
    constexpr int kTri = (P * (P + 1)) / 2;
    __m256d v_h256[kTri];
    __m128d v_h128[kTri];
    if (sample_h_row) {
        for (int k = 0; k < kTri; ++k) {
            v_h256[k] = _mm256_setzero_pd();
            v_h128[k] = _mm_setzero_pd();
        }
    }

    int rx = 0;
    for (; rx + 4 <= rw; rx += 4) {
        const int x = x0 + rx;
        const __m256d u = _mm256_mul_pd(_mm256_sub_pd(vx, v_cx), v_invs);
        vx = _mm256_add_pd(vx, v_step);

        const __m256d tl = _mm256_cvtps_pd(_mm_loadu_ps(rm1 + x - 1));
        const __m256d tc = _mm256_cvtps_pd(_mm_loadu_ps(rm1 + x));
        const __m256d tr = _mm256_cvtps_pd(_mm_loadu_ps(rm1 + x + 1));

        const __m256d ml = _mm256_cvtps_pd(_mm_loadu_ps(r0 + x - 1));
        const __m256d c0 = _mm256_cvtps_pd(_mm_loadu_ps(r0 + x));
        const __m256d mr = _mm256_cvtps_pd(_mm_loadu_ps(r0 + x + 1));

        const __m256d bl = _mm256_cvtps_pd(_mm_loadu_ps(rp1 + x - 1));
        const __m256d bc = _mm256_cvtps_pd(_mm_loadu_ps(rp1 + x));
        const __m256d br = _mm256_cvtps_pd(_mm_loadu_ps(rp1 + x + 1));

        const __m256d t0 = _mm256_sub_pd(c0, v_mean);
        const __m256d gx_pos = _mm256_add_pd(_mm256_add_pd(tr, _mm256_mul_pd(v_two, mr)), br);
        const __m256d gx_neg = _mm256_add_pd(_mm256_add_pd(tl, _mm256_mul_pd(v_two, ml)), bl);
        const __m256d gx = _mm256_mul_pd(_mm256_sub_pd(gx_pos, gx_neg), v_gs);

        const __m256d gy_pos = _mm256_add_pd(_mm256_add_pd(bl, _mm256_mul_pd(v_two, bc)), br);
        const __m256d gy_neg = _mm256_add_pd(_mm256_add_pd(tl, _mm256_mul_pd(v_two, tc)), tr);
        const __m256d gy = _mm256_mul_pd(_mm256_sub_pd(gy_pos, gy_neg), v_gs);

        _mm_storeu_ps(dst_t0 + rx, _mm256_cvtpd_ps(t0));
        _mm_storeu_ps(dst_gx + rx, _mm256_cvtpd_ps(gx));
        _mm_storeu_ps(dst_gy + rx, _mm256_cvtpd_ps(gy));

        v_norm = _mm256_add_pd(v_norm, _mm256_mul_pd(t0, t0));

        __m256d J[P];
        if constexpr (P == 6) {
            J[0] = _mm256_mul_pd(gx, u);
            J[1] = _mm256_mul_pd(gy, u);
            J[2] = _mm256_mul_pd(gx, v_vv);
            J[3] = _mm256_mul_pd(gy, v_vv);
            J[4] = gx;
            J[5] = gy;
        } else {
            const __m256d guv = _mm256_add_pd(_mm256_mul_pd(gx, u), _mm256_mul_pd(gy, v_vv));
            const __m256d neg_guv = _mm256_sub_pd(_mm256_setzero_pd(), guv);
            J[0] = _mm256_mul_pd(gx, u);
            J[1] = _mm256_mul_pd(gy, u);
            J[2] = _mm256_mul_pd(u, neg_guv);
            J[3] = _mm256_mul_pd(gx, v_vv);
            J[4] = _mm256_mul_pd(gy, v_vv);
            J[5] = _mm256_mul_pd(v_vv, neg_guv);
            J[6] = gx;
            J[7] = gy;
        }

        for (int r = 0; r < P; ++r) {
            v_js[r] = _mm256_add_pd(v_js[r], J[r]);
            v_tv[r] = _mm256_add_pd(v_tv[r], _mm256_mul_pd(J[r], t0));
        }

        if (sample_h_row) {
            if (!stride2) {
                int idx = 0;
                for (int r = 0; r < P; ++r) {
                    const __m256d jr = J[r];
                    for (int c = r; c < P; ++c) {
                        v_h256[idx] = _mm256_add_pd(v_h256[idx], _mm256_mul_pd(jr, J[c]));
                        ++idx;
                    }
                }
            } else {
                __m128d j_even[P];
                for (int r = 0; r < P; ++r) {
                    j_even[r] = _mm_shuffle_pd(
                        _mm256_castpd256_pd128(J[r]), _mm256_extractf128_pd(J[r], 1), 0);
                }
                int idx = 0;
                for (int r = 0; r < P; ++r) {
                    const __m128d jr = j_even[r];
                    for (int c = r; c < P; ++c) {
                        v_h128[idx] = _mm_add_pd(v_h128[idx], _mm_mul_pd(jr, j_even[c]));
                        ++idx;
                    }
                }
            }
        }
    }

    double s_norm = hsum_pd4(v_norm);
    double s_js[P];
    double s_tv[P];
    for (int r = 0; r < P; ++r) {
        s_js[r] = hsum_pd4(v_js[r]);
        s_tv[r] = hsum_pd4(v_tv[r]);
    }
    double s_h[kTri]{};
    if (sample_h_row) {
        if (!stride2) {
            for (int k = 0; k < kTri; ++k) {
                s_h[k] = hsum_pd4(v_h256[k]);
            }
        } else {
            for (int k = 0; k < kTri; ++k) {
                s_h[k] = _mm_cvtsd_f64(_mm_hadd_pd(v_h128[k], v_h128[k]));
            }
        }
    }

    for (; rx < rw; ++rx) {
        const int x = x0 + rx;
        const double u = (static_cast<double>(x) - cx) * inv_s;
        const double t0 = static_cast<double>(r0[x]) - mean_t;
        const double tl = static_cast<double>(rm1[x - 1]);
        const double tc = static_cast<double>(rm1[x]);
        const double tr = static_cast<double>(rm1[x + 1]);
        const double ml = static_cast<double>(r0[x - 1]);
        const double mr = static_cast<double>(r0[x + 1]);
        const double bl = static_cast<double>(rp1[x - 1]);
        const double bc = static_cast<double>(rp1[x]);
        const double br = static_cast<double>(rp1[x + 1]);
        const double gx = ((tr + 2.0 * mr + br) - (tl + 2.0 * ml + bl)) * g_scale;
        const double gy = ((bl + 2.0 * bc + br) - (tl + 2.0 * tc + tr)) * g_scale;
        dst_t0[rx] = static_cast<float>(t0);
        dst_gx[rx] = static_cast<float>(gx);
        dst_gy[rx] = static_cast<float>(gy);
        s_norm += t0 * t0;

        double J[P];
        if constexpr (P == 6) {
            J[0] = gx * u; J[1] = gy * u; J[2] = gx * v;
            J[3] = gy * v; J[4] = gx;     J[5] = gy;
        } else {
            const double guv = gx * u + gy * v;
            J[0] = gx * u; J[1] = gy * u; J[2] = -u * guv;
            J[3] = gx * v; J[4] = gy * v; J[5] = -v * guv;
            J[6] = gx;     J[7] = gy;
        }
        for (int r = 0; r < P; ++r) {
            s_js[r] += J[r];
            s_tv[r] += J[r] * t0;
        }
        if (sample_h_row && ((rx & 1) == 0 || !stride2)) {
            int idx = 0;
            for (int r = 0; r < P; ++r) {
                const double jr = J[r];
                for (int c = r; c < P; ++c) {
                    s_h[idx++] += jr * J[c];
                }
            }
        }
    }

    norm_T2 += s_norm;
    for (int r = 0; r < P; ++r) {
        js[r] += s_js[r];
        tv[r] += s_tv[r];
    }
    if (sample_h_row) {
        for (int k = 0; k < kTri; ++k) {
            H_tri[k] += s_h[k];
        }
    }
}

inline __m256d ecc_bilinear_4_avx2(
    const float* src_data, int w, int h, __m256d sx, __m256d sy
) {
    const __m128i vi_zero = _mm_setzero_si128();
    const __m128i vi_wm2 = _mm_set1_epi32(std::max(0, w - 2));
    const __m128i vi_hm2 = _mm_set1_epi32(std::max(0, h - 2));
    const __m128i ix_v = _mm_min_epi32(_mm_max_epi32(_mm256_cvttpd_epi32(sx), vi_zero), vi_wm2);
    const __m128i iy_v = _mm_min_epi32(_mm_max_epi32(_mm256_cvttpd_epi32(sy), vi_zero), vi_hm2);
    alignas(16) int32_t ix[4], iy[4];
    _mm_store_si128(reinterpret_cast<__m128i*>(ix), ix_v);
    _mm_store_si128(reinterpret_cast<__m128i*>(iy), iy_v);

    const __m256d fx = _mm256_sub_pd(sx, _mm256_cvtepi32_pd(ix_v));
    const __m256d fy = _mm256_sub_pd(sy, _mm256_cvtepi32_pd(iy_v));

    alignas(16) float q00[4], q01[4], q10[4], q11[4];
    for (int m = 0; m < 4; ++m) {
        const float* p0 = src_data + static_cast<int64_t>(iy[m]) * w + ix[m];
        const float* p1 = p0 + w;
        q00[m] = p0[0];
        q01[m] = p0[1];
        q10[m] = p1[0];
        q11[m] = p1[1];
    }
    const __m256d v00 = _mm256_cvtps_pd(_mm_load_ps(q00));
    const __m256d v01 = _mm256_cvtps_pd(_mm_load_ps(q01));
    const __m256d v10 = _mm256_cvtps_pd(_mm_load_ps(q10));
    const __m256d v11 = _mm256_cvtps_pd(_mm_load_ps(q11));

    const __m256d v_one = _mm256_set1_pd(1.0);
    const __m256d top = _mm256_add_pd(v00, _mm256_mul_pd(fx, _mm256_sub_pd(v01, v00)));
    const __m256d bot = _mm256_add_pd(v10, _mm256_mul_pd(fx, _mm256_sub_pd(v11, v10)));
    return _mm256_add_pd(
        _mm256_mul_pd(top, _mm256_sub_pd(v_one, fy)),
        _mm256_mul_pd(bot, fy));
}

}

void ecc_prepare_level_row_avx2(
    const float* rm1, const float* r0, const float* rp1,
    int x0, int rw, double cx, double inv_s, double mean_t, double g_scale, double v,
    int p_count, bool sample_h_row, bool stride2,
    float* dst_t0, float* dst_gx, float* dst_gy,
    double& norm_T2, double* js, double* tv, double* H_tri
) {
    if (p_count == 6) {
        ecc_prepare_level_row_impl<6>(
            rm1, r0, rp1, x0, rw, cx, inv_s, mean_t, g_scale, v,
            sample_h_row, stride2, dst_t0, dst_gx, dst_gy, norm_T2, js, tv, H_tri);
    } else {
        ecc_prepare_level_row_impl<8>(
            rm1, r0, rp1, x0, rw, cx, inv_s, mean_t, g_scale, v,
            sample_h_row, stride2, dst_t0, dst_gx, dst_gy, norm_T2, js, tv, H_tri);
    }
}

void ecc_ic_pass_all_in_row_p6_avx2(
    const float* src_data, int w, int h,
    const float* t0_row, const float* gx_row, const float* gy_row, int rw,
    double sx0, double sy0, double dsx, double dsy,
    double u0, double inv_s, double v,
    double& rs_iw, double& rs_iw2, double& rs_tiw, double* raw_g
) {
    __m256d v_iw = _mm256_setzero_pd();
    __m256d v_iw2 = _mm256_setzero_pd();
    __m256d v_tiw = _mm256_setzero_pd();
    __m256d v_rg[6];
    for (int k = 0; k < 6; ++k) {
        v_rg[k] = _mm256_setzero_pd();
    }
    const __m256d v_offsets = _mm256_setr_pd(0.0, 1.0, 2.0, 3.0);
    const __m256d v_dsx = _mm256_set1_pd(dsx);
    const __m256d v_dsy = _mm256_set1_pd(dsy);
    const __m256d v_invs = _mm256_set1_pd(inv_s);
    const __m256d v_vv = _mm256_set1_pd(v);
    __m256d v_sx = _mm256_add_pd(_mm256_set1_pd(sx0), _mm256_mul_pd(v_offsets, v_dsx));
    __m256d v_sy = _mm256_add_pd(_mm256_set1_pd(sy0), _mm256_mul_pd(v_offsets, v_dsy));
    __m256d v_u = _mm256_add_pd(_mm256_set1_pd(u0), _mm256_mul_pd(v_offsets, v_invs));
    const __m256d v_dsx4 = _mm256_set1_pd(dsx * 4.0);
    const __m256d v_dsy4 = _mm256_set1_pd(dsy * 4.0);
    const __m256d v_invs4 = _mm256_set1_pd(inv_s * 4.0);

    int rx = 0;
    for (; rx + 4 <= rw; rx += 4) {
        const __m256d iw = ecc_bilinear_4_avx2(src_data, w, h, v_sx, v_sy);
        const __m256d t0 = _mm256_cvtps_pd(_mm_loadu_ps(t0_row + rx));
        const __m256d gxw = _mm256_mul_pd(_mm256_cvtps_pd(_mm_loadu_ps(gx_row + rx)), iw);
        const __m256d gyw = _mm256_mul_pd(_mm256_cvtps_pd(_mm_loadu_ps(gy_row + rx)), iw);

        v_iw = _mm256_add_pd(v_iw, iw);
        v_iw2 = _mm256_add_pd(v_iw2, _mm256_mul_pd(iw, iw));
        v_tiw = _mm256_add_pd(v_tiw, _mm256_mul_pd(t0, iw));

        v_rg[0] = _mm256_add_pd(v_rg[0], _mm256_mul_pd(gxw, v_u));
        v_rg[1] = _mm256_add_pd(v_rg[1], _mm256_mul_pd(gyw, v_u));
        v_rg[2] = _mm256_add_pd(v_rg[2], _mm256_mul_pd(gxw, v_vv));
        v_rg[3] = _mm256_add_pd(v_rg[3], _mm256_mul_pd(gyw, v_vv));
        v_rg[4] = _mm256_add_pd(v_rg[4], gxw);
        v_rg[5] = _mm256_add_pd(v_rg[5], gyw);

        v_sx = _mm256_add_pd(v_sx, v_dsx4);
        v_sy = _mm256_add_pd(v_sy, v_dsy4);
        v_u = _mm256_add_pd(v_u, v_invs4);
    }

    double s_iw = hsum_pd4(v_iw);
    double s_iw2 = hsum_pd4(v_iw2);
    double s_tiw = hsum_pd4(v_tiw);
    double s_rg[6];
    for (int k = 0; k < 6; ++k) {
        s_rg[k] = hsum_pd4(v_rg[k]);
    }

    double sx = sx0 + static_cast<double>(rx) * dsx;
    double sy = sy0 + static_cast<double>(rx) * dsy;
    double u = u0 + static_cast<double>(rx) * inv_s;
    for (; rx < rw; ++rx) {
        int ix = static_cast<int>(sx);
        int iy = static_cast<int>(sy);
        if (ix >= w - 1) ix = w - 2; else if (ix < 0) ix = 0;
        if (iy >= h - 1) iy = h - 2; else if (iy < 0) iy = 0;
        const double fx = sx - static_cast<double>(ix);
        const double fy = sy - static_cast<double>(iy);
        const float* p0 = src_data + static_cast<int64_t>(iy) * w + ix;
        const float* p1 = p0 + w;
        const double v00 = p0[0], v01 = p0[1], v10 = p1[0], v11 = p1[1];
        const double iw = (v00 + fx * (v01 - v00)) * (1.0 - fy)
                        + (v10 + fx * (v11 - v10)) * fy;
        const double t0 = t0_row[rx];
        const double gxw = static_cast<double>(gx_row[rx]) * iw;
        const double gyw = static_cast<double>(gy_row[rx]) * iw;
        s_iw += iw;
        s_iw2 += iw * iw;
        s_tiw += t0 * iw;
        s_rg[0] += gxw * u;
        s_rg[1] += gyw * u;
        s_rg[2] += gxw * v;
        s_rg[3] += gyw * v;
        s_rg[4] += gxw;
        s_rg[5] += gyw;
        sx += dsx;
        sy += dsy;
        u += inv_s;
    }

    rs_iw += s_iw;
    rs_iw2 += s_iw2;
    rs_tiw += s_tiw;
    for (int k = 0; k < 6; ++k) {
        raw_g[k] += s_rg[k];
    }
}

void ecc_ic_pass_all_in_row_p8_avx2(
    const float* src_data, int w, int h,
    const float* t0_row, const float* gx_row, const float* gy_row, int rw,
    double nsx0, double nsy0, double den0,
    double d_nsx, double d_nsy, double d_den,
    double u0, double inv_s, double v,
    double& rs_iw, double& rs_iw2, double& rs_tiw, double* raw_g
) {
    __m256d v_iw = _mm256_setzero_pd();
    __m256d v_iw2 = _mm256_setzero_pd();
    __m256d v_tiw = _mm256_setzero_pd();
    __m256d v_rg[8];
    for (int k = 0; k < 8; ++k) {
        v_rg[k] = _mm256_setzero_pd();
    }
    const __m256d v_one = _mm256_set1_pd(1.0);
    const __m256d v_offsets = _mm256_setr_pd(0.0, 1.0, 2.0, 3.0);
    const __m256d v_dnsx = _mm256_set1_pd(d_nsx);
    const __m256d v_dnsy = _mm256_set1_pd(d_nsy);
    const __m256d v_dden = _mm256_set1_pd(d_den);
    const __m256d v_invs = _mm256_set1_pd(inv_s);
    const __m256d v_vv = _mm256_set1_pd(v);
    __m256d v_nsx = _mm256_add_pd(_mm256_set1_pd(nsx0), _mm256_mul_pd(v_offsets, v_dnsx));
    __m256d v_nsy = _mm256_add_pd(_mm256_set1_pd(nsy0), _mm256_mul_pd(v_offsets, v_dnsy));
    __m256d v_den = _mm256_add_pd(_mm256_set1_pd(den0), _mm256_mul_pd(v_offsets, v_dden));
    __m256d v_u = _mm256_add_pd(_mm256_set1_pd(u0), _mm256_mul_pd(v_offsets, v_invs));
    const __m256d v_dnsx4 = _mm256_set1_pd(d_nsx * 4.0);
    const __m256d v_dnsy4 = _mm256_set1_pd(d_nsy * 4.0);
    const __m256d v_dden4 = _mm256_set1_pd(d_den * 4.0);
    const __m256d v_invs4 = _mm256_set1_pd(inv_s * 4.0);

    int rx = 0;
    for (; rx + 4 <= rw; rx += 4) {
        const __m256d inv_d = _mm256_div_pd(v_one, v_den);
        const __m256d sx = _mm256_mul_pd(v_nsx, inv_d);
        const __m256d sy = _mm256_mul_pd(v_nsy, inv_d);
        const __m256d iw = ecc_bilinear_4_avx2(src_data, w, h, sx, sy);

        const __m256d t0 = _mm256_cvtps_pd(_mm_loadu_ps(t0_row + rx));
        const __m256d gxw = _mm256_mul_pd(_mm256_cvtps_pd(_mm_loadu_ps(gx_row + rx)), iw);
        const __m256d gyw = _mm256_mul_pd(_mm256_cvtps_pd(_mm_loadu_ps(gy_row + rx)), iw);
        const __m256d guvw = _mm256_add_pd(_mm256_mul_pd(gxw, v_u), _mm256_mul_pd(gyw, v_vv));

        v_iw = _mm256_add_pd(v_iw, iw);
        v_iw2 = _mm256_add_pd(v_iw2, _mm256_mul_pd(iw, iw));
        v_tiw = _mm256_add_pd(v_tiw, _mm256_mul_pd(t0, iw));

        v_rg[0] = _mm256_add_pd(v_rg[0], _mm256_mul_pd(gxw, v_u));
        v_rg[1] = _mm256_add_pd(v_rg[1], _mm256_mul_pd(gyw, v_u));
        v_rg[2] = _mm256_sub_pd(v_rg[2], _mm256_mul_pd(v_u, guvw));
        v_rg[3] = _mm256_add_pd(v_rg[3], _mm256_mul_pd(gxw, v_vv));
        v_rg[4] = _mm256_add_pd(v_rg[4], _mm256_mul_pd(gyw, v_vv));
        v_rg[5] = _mm256_sub_pd(v_rg[5], _mm256_mul_pd(v_vv, guvw));
        v_rg[6] = _mm256_add_pd(v_rg[6], gxw);
        v_rg[7] = _mm256_add_pd(v_rg[7], gyw);

        v_nsx = _mm256_add_pd(v_nsx, v_dnsx4);
        v_nsy = _mm256_add_pd(v_nsy, v_dnsy4);
        v_den = _mm256_add_pd(v_den, v_dden4);
        v_u = _mm256_add_pd(v_u, v_invs4);
    }

    double s_iw = hsum_pd4(v_iw);
    double s_iw2 = hsum_pd4(v_iw2);
    double s_tiw = hsum_pd4(v_tiw);
    double s_rg[8];
    for (int k = 0; k < 8; ++k) {
        s_rg[k] = hsum_pd4(v_rg[k]);
    }

    double nsx = nsx0 + static_cast<double>(rx) * d_nsx;
    double nsy = nsy0 + static_cast<double>(rx) * d_nsy;
    double den = den0 + static_cast<double>(rx) * d_den;
    double u = u0 + static_cast<double>(rx) * inv_s;
    for (; rx < rw; ++rx) {
        const double inv_d = 1.0 / den;
        const double sx = nsx * inv_d;
        const double sy = nsy * inv_d;
        int ix = static_cast<int>(sx);
        int iy = static_cast<int>(sy);
        if (ix >= w - 1) ix = w - 2; else if (ix < 0) ix = 0;
        if (iy >= h - 1) iy = h - 2; else if (iy < 0) iy = 0;
        const double fx = sx - static_cast<double>(ix);
        const double fy = sy - static_cast<double>(iy);
        const float* p0 = src_data + static_cast<int64_t>(iy) * w + ix;
        const float* p1 = p0 + w;
        const double v00 = p0[0], v01 = p0[1], v10 = p1[0], v11 = p1[1];
        const double iw = (v00 + fx * (v01 - v00)) * (1.0 - fy)
                        + (v10 + fx * (v11 - v10)) * fy;
        const double t0 = t0_row[rx];
        const double gxw = static_cast<double>(gx_row[rx]) * iw;
        const double gyw = static_cast<double>(gy_row[rx]) * iw;
        const double guvw = gxw * u + gyw * v;
        s_iw += iw;
        s_iw2 += iw * iw;
        s_tiw += t0 * iw;
        s_rg[0] += gxw * u;
        s_rg[1] += gyw * u;
        s_rg[2] -= u * guvw;
        s_rg[3] += gxw * v;
        s_rg[4] += gyw * v;
        s_rg[5] -= v * guvw;
        s_rg[6] += gxw;
        s_rg[7] += gyw;
        nsx += d_nsx;
        nsy += d_nsy;
        den += d_den;
        u += inv_s;
    }

    rs_iw += s_iw;
    rs_iw2 += s_iw2;
    rs_tiw += s_tiw;
    for (int k = 0; k < 8; ++k) {
        raw_g[k] += s_rg[k];
    }
}

namespace {

inline void transpose_8x8_u16(
    __m128i r0, __m128i r1, __m128i r2, __m128i r3,
    __m128i r4, __m128i r5, __m128i r6, __m128i r7,
    __m128i& c0, __m128i& c1, __m128i& c2, __m128i& c3,
    __m128i& c4, __m128i& c5, __m128i& c6, __m128i& c7
) {
    const __m128i t0 = _mm_unpacklo_epi16(r0, r1);
    const __m128i t1 = _mm_unpackhi_epi16(r0, r1);
    const __m128i t2 = _mm_unpacklo_epi16(r2, r3);
    const __m128i t3 = _mm_unpackhi_epi16(r2, r3);
    const __m128i t4 = _mm_unpacklo_epi16(r4, r5);
    const __m128i t5 = _mm_unpackhi_epi16(r4, r5);
    const __m128i t6 = _mm_unpacklo_epi16(r6, r7);
    const __m128i t7 = _mm_unpackhi_epi16(r6, r7);

    const __m128i u0 = _mm_unpacklo_epi32(t0, t2);
    const __m128i u1 = _mm_unpackhi_epi32(t0, t2);
    const __m128i u2 = _mm_unpacklo_epi32(t1, t3);
    const __m128i u3 = _mm_unpackhi_epi32(t1, t3);
    const __m128i u4 = _mm_unpacklo_epi32(t4, t6);
    const __m128i u5 = _mm_unpackhi_epi32(t4, t6);
    const __m128i u6 = _mm_unpacklo_epi32(t5, t7);
    const __m128i u7 = _mm_unpackhi_epi32(t5, t7);

    c0 = _mm_unpacklo_epi64(u0, u4);
    c1 = _mm_unpackhi_epi64(u0, u4);
    c2 = _mm_unpacklo_epi64(u1, u5);
    c3 = _mm_unpackhi_epi64(u1, u5);
    c4 = _mm_unpacklo_epi64(u2, u6);
    c5 = _mm_unpackhi_epi64(u2, u6);
    c6 = _mm_unpacklo_epi64(u3, u7);
    c7 = _mm_unpackhi_epi64(u3, u7);
}

inline void transpose_8rows_to_cols(
    const uint16_t* src, int64_t src_sy, int64_t y0, int64_t w, uint16_t* dst
) {
    const uint16_t* r0 = src + (y0 + 0) * src_sy;
    const uint16_t* r1 = src + (y0 + 1) * src_sy;
    const uint16_t* r2 = src + (y0 + 2) * src_sy;
    const uint16_t* r3 = src + (y0 + 3) * src_sy;
    const uint16_t* r4 = src + (y0 + 4) * src_sy;
    const uint16_t* r5 = src + (y0 + 5) * src_sy;
    const uint16_t* r6 = src + (y0 + 6) * src_sy;
    const uint16_t* r7 = src + (y0 + 7) * src_sy;
    int64_t x = 0;
    for (; x + 8 <= w; x += 8) {
        __m128i c0, c1, c2, c3, c4, c5, c6, c7;
        transpose_8x8_u16(
            _mm_loadu_si128(reinterpret_cast<const __m128i*>(r0 + x)),
            _mm_loadu_si128(reinterpret_cast<const __m128i*>(r1 + x)),
            _mm_loadu_si128(reinterpret_cast<const __m128i*>(r2 + x)),
            _mm_loadu_si128(reinterpret_cast<const __m128i*>(r3 + x)),
            _mm_loadu_si128(reinterpret_cast<const __m128i*>(r4 + x)),
            _mm_loadu_si128(reinterpret_cast<const __m128i*>(r5 + x)),
            _mm_loadu_si128(reinterpret_cast<const __m128i*>(r6 + x)),
            _mm_loadu_si128(reinterpret_cast<const __m128i*>(r7 + x)),
            c0, c1, c2, c3, c4, c5, c6, c7);
        uint16_t* d = dst + x * 8;
        _mm_storeu_si128(reinterpret_cast<__m128i*>(d + 0), c0);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(d + 8), c1);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(d + 16), c2);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(d + 24), c3);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(d + 32), c4);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(d + 40), c5);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(d + 48), c6);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(d + 56), c7);
    }
    for (; x < w; ++x) {
        uint16_t* d = dst + x * 8;
        d[0] = r0[x]; d[1] = r1[x]; d[2] = r2[x]; d[3] = r3[x];
        d[4] = r4[x]; d[5] = r5[x]; d[6] = r6[x]; d[7] = r7[x];
    }
}

inline void transpose_cols_to_8rows(
    const uint16_t* src, uint16_t* out, int64_t out_sy, int64_t y0, int64_t w
) {
    uint16_t* r0 = out + (y0 + 0) * out_sy;
    uint16_t* r1 = out + (y0 + 1) * out_sy;
    uint16_t* r2 = out + (y0 + 2) * out_sy;
    uint16_t* r3 = out + (y0 + 3) * out_sy;
    uint16_t* r4 = out + (y0 + 4) * out_sy;
    uint16_t* r5 = out + (y0 + 5) * out_sy;
    uint16_t* r6 = out + (y0 + 6) * out_sy;
    uint16_t* r7 = out + (y0 + 7) * out_sy;
    int64_t x = 0;
    for (; x + 8 <= w; x += 8) {
        const uint16_t* s = src + x * 8;
        __m128i o0, o1, o2, o3, o4, o5, o6, o7;
        transpose_8x8_u16(
            _mm_loadu_si128(reinterpret_cast<const __m128i*>(s + 0)),
            _mm_loadu_si128(reinterpret_cast<const __m128i*>(s + 8)),
            _mm_loadu_si128(reinterpret_cast<const __m128i*>(s + 16)),
            _mm_loadu_si128(reinterpret_cast<const __m128i*>(s + 24)),
            _mm_loadu_si128(reinterpret_cast<const __m128i*>(s + 32)),
            _mm_loadu_si128(reinterpret_cast<const __m128i*>(s + 40)),
            _mm_loadu_si128(reinterpret_cast<const __m128i*>(s + 48)),
            _mm_loadu_si128(reinterpret_cast<const __m128i*>(s + 56)),
            o0, o1, o2, o3, o4, o5, o6, o7);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(r0 + x), o0);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(r1 + x), o1);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(r2 + x), o2);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(r3 + x), o3);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(r4 + x), o4);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(r5 + x), o5);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(r6 + x), o6);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(r7 + x), o7);
    }
    for (; x < w; ++x) {
        const uint16_t* s = src + x * 8;
        r0[x] = s[0]; r1[x] = s[1]; r2[x] = s[2]; r3[x] = s[3];
        r4[x] = s[4]; r5[x] = s[5]; r6[x] = s[6]; r7[x] = s[7];
    }
}

template <typename SrcT, typename DstT>
int select_a_with_bg_row_impl(
    int32_t* b_row, const int32_t* response, int64_t width,
    const SrcT* irow, DstT* orow, int64_t is1, int64_t is2, int64_t os1, int64_t os2,
    float* bg_row, uint32_t* st_row,
    int64_t scale, bool first, int state
) {
    constexpr int32_t kMaxResp = 65535 * 16;
    constexpr int32_t kBlendLim = 65536;
    constexpr int kSat = 0;
    constexpr int kSharp = 1;
    constexpr int kBg = 2;

    if (first) {
        for (int64_t x = 0; x < width; ++x) {
            int32_t sc = response[x];
            if (sc > kMaxResp) {
                sc = kMaxResp;
            }
            const bool collect = sc < kBlendLim;
            if (collect) {
                state = kBg;
            } else if (state == kSat && sc != kMaxResp) {
                state = kSharp;
            }
            const SrcT* sp = irow + x * is1;
            DstT* dp = orow + x * os1;
            const int64_t v0 = static_cast<int64_t>(sp[0]) * scale;
            const int64_t v1 = static_cast<int64_t>(sp[is2]) * scale;
            const int64_t v2 = static_cast<int64_t>(sp[2 * is2]) * scale;
            if (collect) {
                const int64_t px_off = x * 5;
                st_row[px_off + 4] = static_cast<uint32_t>(sc >> 4);
                const float wt = (sc != 0) ? 1.0f : 0.0f;
                bg_row[px_off + 3] = wt;
                bg_row[px_off + 0] = static_cast<float>(v0) * wt;
                bg_row[px_off + 1] = static_cast<float>(v1) * wt;
                bg_row[px_off + 2] = static_cast<float>(v2) * wt;
            }
            dp[0] = static_cast<DstT>(v0);
            dp[os2] = static_cast<DstT>(v1);
            dp[2 * os2] = static_cast<DstT>(v2);
            b_row[x] = sc;
        }
        return state;
    }

    const __m256i v_max_resp = _mm256_set1_epi32(kMaxResp);
    const __m256i v_blend_lim = _mm256_set1_epi32(kBlendLim);
    int64_t x = 0;
    while (x < width) {
        if (state != kSat && x + 8 <= width) {
            const __m256i bv = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b_row + x));
            const __m256i rv = _mm256_min_epi32(
                _mm256_loadu_si256(reinterpret_cast<const __m256i*>(response + x)), v_max_resp);
            const __m256i active = _mm256_or_si256(
                _mm256_cmpgt_epi32(rv, bv),
                _mm256_cmpgt_epi32(v_blend_lim, bv));
            if (_mm256_testz_si256(active, active)) {
                x += 8;
                continue;
            }
        }
        const int64_t x_end = (state != kSat && x + 8 <= width) ? (x + 8) : width;
        for (; x < x_end; ++x) {
            const int32_t prev = b_row[x];
            if (prev == kMaxResp) {
                continue;
            }
            int32_t sc = response[x];
            if (sc > kMaxResp) {
                sc = kMaxResp;
            }
            const bool take = sc > prev;
            const bool collect = prev < kBlendLim && sc < kBlendLim;
            if (collect) {
                state = kBg;
            } else if (state == kSat && sc != kMaxResp) {
                state = kSharp;
            }
            if (!(collect || take)) {
                continue;
            }
            float factor = 1.0f;
            float weight = 0.0f;
            const int64_t px_off = x * 5;
            if (collect) {
                const uint32_t cur_code = static_cast<uint32_t>(sc >> 4);
                const uint32_t packed = st_row[px_off + 4];
                uint32_t minimum = packed & 4095u;
                uint32_t second = packed >> 12u;
                if (sc == 0) {
                    if (minimum) {
                        st_row[px_off + 4] = second << 12u;
                    }
                    continue;
                }
                if (take) {
                    second = static_cast<uint32_t>(prev >> 4);
                    const float ratio = static_cast<float>(prev) / static_cast<float>(sc);
                    factor = ratio * ratio;
                    factor *= factor;
                    weight = 1.0f;
                    bg_row[px_off + 3] = bg_row[px_off + 3] * factor + weight;
                } else {
                    if (cur_code > second) {
                        second = cur_code;
                    }
                    const float ratio = static_cast<float>(sc) / static_cast<float>(prev);
                    weight = ratio * ratio;
                    weight *= weight;
                    bg_row[px_off + 3] += weight;
                }
                if (cur_code < minimum) {
                    minimum = cur_code;
                }
                st_row[px_off + 4] = (second << 12u) | minimum;
            }
            const SrcT* sp = irow + x * is1;
            const int64_t v0 = static_cast<int64_t>(sp[0]) * scale;
            const int64_t v1 = static_cast<int64_t>(sp[is2]) * scale;
            const int64_t v2 = static_cast<int64_t>(sp[2 * is2]) * scale;
            if (collect) {
                bg_row[px_off + 0] = bg_row[px_off + 0] * factor + static_cast<float>(v0) * weight;
                bg_row[px_off + 1] = bg_row[px_off + 1] * factor + static_cast<float>(v1) * weight;
                bg_row[px_off + 2] = bg_row[px_off + 2] * factor + static_cast<float>(v2) * weight;
            }
            if (take) {
                DstT* dp = orow + x * os1;
                dp[0] = static_cast<DstT>(v0);
                dp[os2] = static_cast<DstT>(v1);
                dp[2 * os2] = static_cast<DstT>(v2);
                b_row[x] = sc;
            }
        }
    }
    return state;
}

inline void deinterleave_rgb8(const uint16_t* p, __m256i& c0, __m256i& c1, __m256i& c2) {
    const __m256i lo = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p));
    const __m256i hi = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p + 8));
    c0 = _mm256_or_si256(
        _mm256_shuffle_epi8(lo, _mm256_setr_epi8(
            0, 1, -1, -1, 6, 7, -1, -1, 12, 13, -1, -1, -1, -1, -1, -1,
            8, 9, -1, -1, 14, 15, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1)),
        _mm256_shuffle_epi8(hi, _mm256_setr_epi8(
            -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, 2, 3, -1, -1,
            -1, -1, -1, -1, -1, -1, -1, -1, 4, 5, -1, -1, 10, 11, -1, -1)));
    c1 = _mm256_or_si256(
        _mm256_shuffle_epi8(lo, _mm256_setr_epi8(
            2, 3, -1, -1, 8, 9, -1, -1, 14, 15, -1, -1, -1, -1, -1, -1,
            10, 11, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1)),
        _mm256_shuffle_epi8(hi, _mm256_setr_epi8(
            -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, 4, 5, -1, -1,
            -1, -1, -1, -1, 0, 1, -1, -1, 6, 7, -1, -1, 12, 13, -1, -1)));
    c2 = _mm256_or_si256(
        _mm256_shuffle_epi8(lo, _mm256_setr_epi8(
            4, 5, -1, -1, 10, 11, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1,
            12, 13, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1)),
        _mm256_shuffle_epi8(hi, _mm256_setr_epi8(
            -1, -1, -1, -1, -1, -1, -1, -1, 0, 1, -1, -1, 6, 7, -1, -1,
            -1, -1, -1, -1, 2, 3, -1, -1, 8, 9, -1, -1, 14, 15, -1, -1)));
}

inline void deinterleave_rgb8(const uint8_t* p, __m256i& c0, __m256i& c1, __m256i& c2) {
    const __m256i src = _mm256_inserti128_si256(
        _mm256_castsi128_si256(_mm_loadu_si128(reinterpret_cast<const __m128i*>(p))),
        _mm_loadu_si128(reinterpret_cast<const __m128i*>(p + 8)), 1);
    c0 = _mm256_shuffle_epi8(src, _mm256_setr_epi8(
        0, -1, -1, -1, 3, -1, -1, -1, 6, -1, -1, -1, 9, -1, -1, -1,
        4, -1, -1, -1, 7, -1, -1, -1, 10, -1, -1, -1, 13, -1, -1, -1));
    c1 = _mm256_shuffle_epi8(src, _mm256_setr_epi8(
        1, -1, -1, -1, 4, -1, -1, -1, 7, -1, -1, -1, 10, -1, -1, -1,
        5, -1, -1, -1, 8, -1, -1, -1, 11, -1, -1, -1, 14, -1, -1, -1));
    c2 = _mm256_shuffle_epi8(src, _mm256_setr_epi8(
        2, -1, -1, -1, 5, -1, -1, -1, 8, -1, -1, -1, 11, -1, -1, -1,
        6, -1, -1, -1, 9, -1, -1, -1, 12, -1, -1, -1, 15, -1, -1, -1));
}

inline void reverse_rgb_u16x24(__m128i s0, __m128i s8, __m128i s16, __m128i out[3]) {
    out[0] = _mm_or_si128(
        _mm_shuffle_epi8(s0, _mm_setr_epi8(4, 5, 2, 3, 0, 1, 10, 11, 8, 9, 6, 7, -1, -1, 14, 15)),
        _mm_shuffle_epi8(s8, _mm_setr_epi8(-1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, 0, 1, -1, -1)));
    out[1] = _mm_or_si128(
        _mm_or_si128(
            _mm_shuffle_epi8(s0, _mm_setr_epi8(12, 13, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1)),
            _mm_shuffle_epi8(s8, _mm_setr_epi8(-1, -1, 6, 7, 4, 5, 2, 3, 12, 13, 10, 11, 8, 9, -1, -1))),
        _mm_shuffle_epi8(s16, _mm_setr_epi8(-1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, 2, 3)));
    out[2] = _mm_or_si128(
        _mm_shuffle_epi8(s8, _mm_setr_epi8(-1, -1, 14, 15, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1)),
        _mm_shuffle_epi8(s16, _mm_setr_epi8(0, 1, -1, -1, 8, 9, 6, 7, 4, 5, 14, 15, 12, 13, 10, 11)));
}

template <bool Rev>
inline void a_output_samples(const uint16_t* p, __m128i out[3]) {
    const __m128i s0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p));
    const __m128i s8 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p + 8));
    const __m128i s16 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p + 16));
    if constexpr (!Rev) {
        out[0] = s0;
        out[1] = s8;
        out[2] = s16;
    } else {
        reverse_rgb_u16x24(s0, s8, s16, out);
    }
}

template <bool Rev>
inline void a_output_samples(const uint8_t* p, __m128i out[3]) {
    const __m128i w0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p));
    const __m128i w4 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p + 4));
    const __m128i w8 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p + 8));
    if constexpr (!Rev) {
        out[0] = _mm_shuffle_epi8(w0, _mm_setr_epi8(-1, 0, -1, 1, -1, 2, -1, 3, -1, 4, -1, 5, -1, 6, -1, 7));
        out[1] = _mm_shuffle_epi8(w4, _mm_setr_epi8(-1, 4, -1, 5, -1, 6, -1, 7, -1, 8, -1, 9, -1, 10, -1, 11));
        out[2] = _mm_shuffle_epi8(w8, _mm_setr_epi8(-1, 8, -1, 9, -1, 10, -1, 11, -1, 12, -1, 13, -1, 14, -1, 15));
    } else {
        out[0] = _mm_shuffle_epi8(w0, _mm_setr_epi8(-1, 2, -1, 1, -1, 0, -1, 5, -1, 4, -1, 3, -1, 8, -1, 7));
        out[1] = _mm_shuffle_epi8(w4, _mm_setr_epi8(-1, 2, -1, 7, -1, 6, -1, 5, -1, 10, -1, 9, -1, 8, -1, 13));
        out[2] = _mm_shuffle_epi8(w8, _mm_setr_epi8(-1, 8, -1, 7, -1, 12, -1, 11, -1, 10, -1, 15, -1, 14, -1, 13));
    }
}

inline void a_sample_masks(__m256i pixels, __m128i masks[3]) {
    const __m256i g0 = _mm256_permutevar8x32_epi32(pixels, _mm256_setr_epi32(0, 0, 0, 1, 1, 1, 2, 2));
    const __m256i g1 = _mm256_permutevar8x32_epi32(pixels, _mm256_setr_epi32(2, 3, 3, 3, 4, 4, 4, 5));
    const __m256i g2 = _mm256_permutevar8x32_epi32(pixels, _mm256_setr_epi32(5, 5, 6, 6, 6, 7, 7, 7));
    masks[0] = _mm_packs_epi32(_mm256_castsi256_si128(g0), _mm256_extracti128_si256(g0, 1));
    masks[1] = _mm_packs_epi32(_mm256_castsi256_si128(g1), _mm256_extracti128_si256(g1, 1));
    masks[2] = _mm_packs_epi32(_mm256_castsi256_si128(g2), _mm256_extracti128_si256(g2, 1));
}

struct ABackground8 {
    __m256 sum[3];
    __m256 total;
    __m256i stat;
};

inline __m256 a_bg_pair(const float* bg, int k, int field) {
    return _mm256_insertf128_ps(_mm256_castps128_ps256(_mm_loadu_ps(bg + 5 * k + field)),
                                _mm_loadu_ps(bg + 5 * (k + 4) + field), 1);
}

inline ABackground8 a_bg_load(const float* bg) {
    ABackground8 v;
    const __m256 a0 = a_bg_pair(bg, 0, 0), a1 = a_bg_pair(bg, 1, 0);
    const __m256 a2 = a_bg_pair(bg, 2, 0), a3 = a_bg_pair(bg, 3, 0);
    const __m256 t0 = _mm256_unpacklo_ps(a0, a1), t1 = _mm256_unpackhi_ps(a0, a1);
    const __m256 t2 = _mm256_unpacklo_ps(a2, a3), t3 = _mm256_unpackhi_ps(a2, a3);
    v.sum[0] = _mm256_shuffle_ps(t0, t2, 0x44);
    v.sum[1] = _mm256_shuffle_ps(t0, t2, 0xEE);
    v.sum[2] = _mm256_shuffle_ps(t1, t3, 0x44);
    v.total = _mm256_shuffle_ps(t1, t3, 0xEE);
    const __m256 b0 = a_bg_pair(bg, 0, 1), b1 = a_bg_pair(bg, 1, 1);
    const __m256 b2 = a_bg_pair(bg, 2, 1), b3 = a_bg_pair(bg, 3, 1);
    v.stat = _mm256_castps_si256(
        _mm256_shuffle_ps(_mm256_unpackhi_ps(b0, b1), _mm256_unpackhi_ps(b2, b3), 0xEE));
    return v;
}

inline void a_bg_store(float* bg, const ABackground8& v) {
    const __m256 t0 = _mm256_unpacklo_ps(v.sum[0], v.sum[1]), t1 = _mm256_unpackhi_ps(v.sum[0], v.sum[1]);
    const __m256 t2 = _mm256_unpacklo_ps(v.sum[2], v.total), t3 = _mm256_unpackhi_ps(v.sum[2], v.total);
    const __m256 rows[4] = {_mm256_shuffle_ps(t0, t2, 0x44), _mm256_shuffle_ps(t0, t2, 0xEE),
                            _mm256_shuffle_ps(t1, t3, 0x44), _mm256_shuffle_ps(t1, t3, 0xEE)};
    for (int k = 0; k < 4; ++k) {
        _mm_storeu_ps(bg + 5 * k, _mm256_castps256_ps128(rows[k]));
        _mm_storeu_ps(bg + 5 * (k + 4), _mm256_extractf128_ps(rows[k], 1));
    }
    alignas(32) uint32_t stat[8];
    _mm256_store_si256(reinterpret_cast<__m256i*>(stat), v.stat);
    for (int k = 0; k < 8; ++k) {
        std::memcpy(bg + 5 * k + 4, &stat[k], sizeof(uint32_t));
    }
}

inline __m256 select_ps(__m256 if_false, __m256 if_true, __m256i mask) {
    return _mm256_blendv_ps(if_false, if_true, _mm256_castsi256_ps(mask));
}

inline __m256i select_epi32(__m256i if_false, __m256i if_true, __m256i mask) {
    return _mm256_blendv_epi8(if_false, if_true, mask);
}

template <typename SrcT, bool Rev, bool First>
int select_a_with_bg_lanes8(
    int32_t* b_row, const int32_t* response, int64_t width,
    const SrcT* irow, uint16_t* orow, float* bg_row, int state, int64_t* done
) {
    constexpr int32_t kMaxResp = 65535 * 16;
    constexpr int32_t kBlendLim = 65536;
    constexpr int kSat = 0;
    constexpr int kSharp = 1;
    constexpr int kBg = 2;
    const __m256i v_max = _mm256_set1_epi32(kMaxResp);
    const __m256i v_limit = _mm256_set1_epi32(kBlendLim);
    const __m256i v_zero = _mm256_setzero_si256();
    const __m256i v_ones = _mm256_set1_epi32(-1);
    const __m256 f_one = _mm256_set1_ps(1.0f);
    const __m256 f_zero = _mm256_setzero_ps();
    constexpr int shift = sizeof(SrcT) == 1 ? 8 : 0;
    int64_t x = 0;
    for (; x + 8 <= width; x += 8) {
        const __m256i prev = First ? v_zero : _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b_row + x));
        const __m256i sc = _mm256_min_epi32(
            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(response + x)), v_max);
        const __m256i live = First ? v_ones : _mm256_xor_si256(_mm256_cmpeq_epi32(prev, v_max), v_ones);
        const __m256i take = First ? v_ones : _mm256_cmpgt_epi32(sc, prev);
        const __m256i collect = _mm256_and_si256(_mm256_cmpgt_epi32(v_limit, prev), _mm256_cmpgt_epi32(v_limit, sc));
        if (_mm256_movemask_epi8(collect) != 0) {
            state = kBg;
        } else if (state == kSat) {
            const __m256i below_max = _mm256_andnot_si256(_mm256_cmpeq_epi32(sc, v_max), live);
            if (_mm256_movemask_epi8(below_max) != 0) {
                state = kSharp;
            }
        }
        if (_mm256_movemask_epi8(_mm256_or_si256(collect, take)) == 0) {
            continue;
        }
        const SrcT* sp = irow + 3 * x - (Rev ? 2 : 0);
        __m256i written = take;
        if (_mm256_movemask_epi8(collect) != 0) {
            float* bg = bg_row + 5 * x;
            ABackground8 v = a_bg_load(bg);
            __m256i c[3];
            deinterleave_rgb8(sp, c[0], c[1], c[2]);
            __m256 val[3];
            for (int ch = 0; ch < 3; ++ch) {
                val[ch] = _mm256_cvtepi32_ps(_mm256_slli_epi32(c[Rev ? 2 - ch : ch], shift));
            }
            const __m256i code = _mm256_srai_epi32(sc, 4);
            const __m256i is_zero = _mm256_cmpeq_epi32(sc, v_zero);
            if constexpr (First) {
                const __m256 weight = select_ps(f_one, f_zero, is_zero);
                v.stat = select_epi32(v.stat, code, collect);
                v.total = select_ps(v.total, weight, collect);
                for (int ch = 0; ch < 3; ++ch) {
                    v.sum[ch] = select_ps(v.sum[ch], _mm256_mul_ps(val[ch], weight), collect);
                }
            } else {
                const __m256 fprev = _mm256_cvtepi32_ps(prev);
                const __m256 fsc = _mm256_cvtepi32_ps(sc);
                const __m256 ratio = _mm256_div_ps(select_ps(fsc, fprev, take), select_ps(fprev, fsc, take));
                __m256 power = _mm256_mul_ps(ratio, ratio);
                power = _mm256_mul_ps(power, power);
                const __m256 factor = select_ps(f_one, power, take);
                const __m256 weight = select_ps(power, f_one, take);
                const __m256 total = select_ps(_mm256_add_ps(v.total, weight),
                                               _mm256_add_ps(_mm256_mul_ps(v.total, factor), f_one), take);
                const __m256i minimum = _mm256_and_si256(v.stat, _mm256_set1_epi32(4095));
                const __m256i second = _mm256_srli_epi32(v.stat, 12);
                const __m256i second_new = select_epi32(
                    _mm256_max_epu32(second, code), _mm256_srai_epi32(prev, 4), take);
                const __m256i stat = _mm256_or_si256(
                    _mm256_slli_epi32(second_new, 12), _mm256_min_epu32(minimum, code));
                const __m256i cleared = _mm256_and_si256(collect, is_zero);
                const __m256i update = _mm256_andnot_si256(is_zero, collect);
                v.stat = select_epi32(select_epi32(v.stat, stat, update), _mm256_slli_epi32(second, 12), cleared);
                v.total = select_ps(v.total, total, update);
                for (int ch = 0; ch < 3; ++ch) {
                    const __m256 sum = _mm256_add_ps(_mm256_mul_ps(v.sum[ch], factor), _mm256_mul_ps(val[ch], weight));
                    v.sum[ch] = select_ps(v.sum[ch], sum, update);
                }
                written = _mm256_andnot_si256(cleared, take);
            }
            a_bg_store(bg, v);
        }
        const int taken = _mm256_movemask_epi8(written);
        if (taken != 0) {
            __m128i samples[3];
            a_output_samples<Rev>(sp, samples);
            uint16_t* dp = orow + 3 * x;
            if (taken != -1) {
                __m128i masks[3];
                a_sample_masks(written, masks);
                for (int g = 0; g < 3; ++g) {
                    const __m128i old = _mm_loadu_si128(reinterpret_cast<const __m128i*>(dp + 8 * g));
                    samples[g] = _mm_blendv_epi8(old, samples[g], masks[g]);
                }
            }
            for (int g = 0; g < 3; ++g) {
                _mm_storeu_si128(reinterpret_cast<__m128i*>(dp + 8 * g), samples[g]);
            }
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(b_row + x), select_epi32(prev, sc, written));
        }
    }
    *done = x;
    return state;
}

inline bool spans_overlap(const void* a, uint64_t a_bytes, const void* b, uint64_t b_bytes) {
    const auto left = reinterpret_cast<uintptr_t>(a);
    const auto right = reinterpret_cast<uintptr_t>(b);
    return left <= right ? right - left < a_bytes : left - right < b_bytes;
}

int64_t select_a_with_bg_columns8(
    int32_t* b_row, const int32_t* response, int64_t width,
    const void* irow, bool src_u8, uint16_t* orow,
    int64_t is1, int64_t is2, int64_t os1, int64_t os2,
    float* bg_row, const uint32_t* st_row, int64_t scale, bool first, int* state
) {
    const bool rev = is2 == -1;
    if (width < 8 || is1 != 3 || (is2 != 1 && !rev) || os1 != 3 || os2 != 1
            || scale != (src_u8 ? 256 : 1)
            || static_cast<const void*>(st_row) != static_cast<const void*>(bg_row)) {
        return 0;
    }
    const uint64_t n = static_cast<uint64_t>(width);
    const uint64_t item = src_u8 ? 1 : 2;
    const void* src = static_cast<const char*>(irow) - (rev ? 2 * item : 0);
    const void* rows[5] = {b_row, orow, bg_row, response, src};
    const uint64_t bytes[5] = {4 * n, 6 * n, 20 * n, 4 * n, 3 * item * n};
    for (int i = 0; i < 3; ++i) {
        for (int j = i + 1; j < 5; ++j) {
            if (spans_overlap(rows[i], bytes[i], rows[j], bytes[j])) {
                return 0;
            }
        }
    }
    int64_t done = 0;
    const auto run = [&](auto impl, const auto* source) {
        return impl(b_row, response, width, source, orow, bg_row, *state, &done);
    };
    if (src_u8) {
        const auto* source = static_cast<const uint8_t*>(irow);
        *state = rev ? (first ? run(select_a_with_bg_lanes8<uint8_t, true, true>, source)
                              : run(select_a_with_bg_lanes8<uint8_t, true, false>, source))
                     : (first ? run(select_a_with_bg_lanes8<uint8_t, false, true>, source)
                              : run(select_a_with_bg_lanes8<uint8_t, false, false>, source));
    } else {
        const auto* source = static_cast<const uint16_t*>(irow);
        *state = rev ? (first ? run(select_a_with_bg_lanes8<uint16_t, true, true>, source)
                              : run(select_a_with_bg_lanes8<uint16_t, true, false>, source))
                     : (first ? run(select_a_with_bg_lanes8<uint16_t, false, true>, source)
                              : run(select_a_with_bg_lanes8<uint16_t, false, false>, source));
    }
    return done;
}

}

void sum_u16_normalized_rgb_row_avx2(const uint16_t* p, int64_t width, double* sums) {
    constexpr float scale = 255.0f / 65535.0f;
    const __m256 v_scale = _mm256_set1_ps(scale);
    __m256d lo[3] = {_mm256_setzero_pd(), _mm256_setzero_pd(), _mm256_setzero_pd()};
    __m256d hi[3] = {_mm256_setzero_pd(), _mm256_setzero_pd(), _mm256_setzero_pd()};
    int64_t x = 0;
    for (; x + 8 <= width; x += 8) {
        __m256i samples[3];
        deinterleave_rgb8(p + 3 * x, samples[0], samples[1], samples[2]);
        for (int c = 0; c < 3; ++c) {
            const __m256 scaled = _mm256_mul_ps(_mm256_cvtepi32_ps(samples[c]), v_scale);
            lo[c] = _mm256_add_pd(lo[c], _mm256_cvtps_pd(_mm256_castps256_ps128(scaled)));
            hi[c] = _mm256_add_pd(hi[c], _mm256_cvtps_pd(_mm256_extractf128_ps(scaled, 1)));
        }
    }
    for (int c = 0; c < 3; ++c) {
        sums[c] = hsum_pd4(_mm256_add_pd(lo[c], hi[c]));
    }
    for (; x < width; ++x) {
        for (int c = 0; c < 3; ++c) {
            sums[c] += static_cast<double>(static_cast<float>(p[3 * x + c]) * scale);
        }
    }
}

void depth_axis_iir_x_unguided_avx2(
    const uint16_t* src, int64_t src_sy,
    uint16_t* out, int64_t out_sy,
    int64_t start, int64_t stop, int64_t w, int64_t cnt,
    uint32_t q, uint32_t t
) {
    const uint32_t t16 = t * 16u;
    const uint32_t t_plus_q = t + q;
    auto& tl_first = thread_scratch<DepthSimdScratch>().first_u16;
    const size_t need16 = static_cast<size_t>(w) * 16u;
    if (tl_first.size() < need16) {
        tl_first.resize(need16);
    } else if (tl_first.capacity() > (1u << 19) && need16 <= (1u << 17)) {
        std::vector<uint16_t>(need16).swap(tl_first);
    }

    const __m256i v_t16 = _mm256_set1_epi32(static_cast<int32_t>(t16));
    const __m256i v_q = _mm256_set1_epi32(static_cast<int32_t>(q));
    const __m256i v_2048 = _mm256_set1_epi32(2048);
    const __m256i v_4 = _mm256_set1_epi32(4);
    const __m256i v_3 = _mm256_set1_epi32(3);
    const __m256i v_1 = _mm256_set1_epi32(1);
    const __m256i v_tpq = _mm256_set1_epi32(static_cast<int32_t>(t_plus_q));
    const int64_t w_vec = w & ~int64_t{7};

    int64_t y = start;
    for (; y + 16 <= stop; y += 16) {
        const uint16_t* r_ptr[16];
        uint16_t* o_ptr[16];
        alignas(32) uint32_t init_acc[16];
        for (int r = 0; r < 16; ++r) {
            r_ptr[r] = src + (y + r) * src_sy;
            o_ptr[r] = out + (y + r) * out_sy;
            const uint64_t s = sum_u16_row_avx2(r_ptr[r], cnt);
            init_acc[r] = static_cast<uint32_t>(
                (((s << 4u) / static_cast<uint64_t>(cnt)) * t_plus_q) & 0xffffffffu);
        }
        __m256i v_acc0 = _mm256_load_si256(reinterpret_cast<const __m256i*>(init_acc));
        __m256i v_acc1 = _mm256_load_si256(reinterpret_cast<const __m256i*>(init_acc + 8));
        uint16_t* first_p = tl_first.data();

        auto fwd_step16 = [&](__m128i c_lo, __m128i c_hi, uint16_t* fp) {
            const __m256i inn0 = _mm256_mullo_epi32(_mm256_cvtepu16_epi32(c_lo), v_t16);
            const __m256i inn1 = _mm256_mullo_epi32(_mm256_cvtepu16_epi32(c_hi), v_t16);
            const __m256i st0 = _mm256_srli_epi32(_mm256_add_epi32(_mm256_add_epi32(v_acc0, v_2048), inn0), 12);
            const __m256i st1 = _mm256_srli_epi32(_mm256_add_epi32(_mm256_add_epi32(v_acc1, v_2048), inn1), 12);
            const __m256i fv0 = _mm256_srli_epi32(_mm256_add_epi32(st0, v_4), 4);
            const __m256i fv1 = _mm256_srli_epi32(_mm256_add_epi32(st1, v_4), 4);
            const __m256i p16 = _mm256_permute4x64_epi64(_mm256_packus_epi32(fv0, fv1), 0xD8);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(fp), p16);
            v_acc0 = _mm256_add_epi32(_mm256_mullo_epi32(st0, v_q), inn0);
            v_acc1 = _mm256_add_epi32(_mm256_mullo_epi32(st1, v_q), inn1);
        };

        for (int64_t x = 0; x < w_vec; x += 8) {
            __m128i a[8], b[8];
            transpose_8x8_u16(
                _mm_loadu_si128(reinterpret_cast<const __m128i*>(r_ptr[0] + x)),
                _mm_loadu_si128(reinterpret_cast<const __m128i*>(r_ptr[1] + x)),
                _mm_loadu_si128(reinterpret_cast<const __m128i*>(r_ptr[2] + x)),
                _mm_loadu_si128(reinterpret_cast<const __m128i*>(r_ptr[3] + x)),
                _mm_loadu_si128(reinterpret_cast<const __m128i*>(r_ptr[4] + x)),
                _mm_loadu_si128(reinterpret_cast<const __m128i*>(r_ptr[5] + x)),
                _mm_loadu_si128(reinterpret_cast<const __m128i*>(r_ptr[6] + x)),
                _mm_loadu_si128(reinterpret_cast<const __m128i*>(r_ptr[7] + x)),
                a[0], a[1], a[2], a[3], a[4], a[5], a[6], a[7]);
            transpose_8x8_u16(
                _mm_loadu_si128(reinterpret_cast<const __m128i*>(r_ptr[8] + x)),
                _mm_loadu_si128(reinterpret_cast<const __m128i*>(r_ptr[9] + x)),
                _mm_loadu_si128(reinterpret_cast<const __m128i*>(r_ptr[10] + x)),
                _mm_loadu_si128(reinterpret_cast<const __m128i*>(r_ptr[11] + x)),
                _mm_loadu_si128(reinterpret_cast<const __m128i*>(r_ptr[12] + x)),
                _mm_loadu_si128(reinterpret_cast<const __m128i*>(r_ptr[13] + x)),
                _mm_loadu_si128(reinterpret_cast<const __m128i*>(r_ptr[14] + x)),
                _mm_loadu_si128(reinterpret_cast<const __m128i*>(r_ptr[15] + x)),
                b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]);
            for (int k = 0; k < 8; ++k) {
                fwd_step16(a[k], b[k], first_p + (x + k) * 16);
            }
        }
        for (int64_t x = w_vec; x < w; ++x) {
            const __m128i ca = _mm_setr_epi16(
                static_cast<int16_t>(r_ptr[0][x]), static_cast<int16_t>(r_ptr[1][x]),
                static_cast<int16_t>(r_ptr[2][x]), static_cast<int16_t>(r_ptr[3][x]),
                static_cast<int16_t>(r_ptr[4][x]), static_cast<int16_t>(r_ptr[5][x]),
                static_cast<int16_t>(r_ptr[6][x]), static_cast<int16_t>(r_ptr[7][x]));
            const __m128i cb = _mm_setr_epi16(
                static_cast<int16_t>(r_ptr[8][x]), static_cast<int16_t>(r_ptr[9][x]),
                static_cast<int16_t>(r_ptr[10][x]), static_cast<int16_t>(r_ptr[11][x]),
                static_cast<int16_t>(r_ptr[12][x]), static_cast<int16_t>(r_ptr[13][x]),
                static_cast<int16_t>(r_ptr[14][x]), static_cast<int16_t>(r_ptr[15][x]));
            fwd_step16(ca, cb, first_p + x * 16);
        }

        const uint16_t* last_f = first_p + (w - 1) * 16;
        v_acc0 = _mm256_mullo_epi32(_mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(last_f))), 4), v_tpq);
        v_acc1 = _mm256_mullo_epi32(_mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(last_f + 8))), 4), v_tpq);

        auto bwd_step16 = [&](__m128i c_lo, __m128i c_hi, const uint16_t* fp, __m128i& out_lo, __m128i& out_hi) {
            const __m256i inn0 = _mm256_mullo_epi32(_mm256_cvtepu16_epi32(c_lo), v_t16);
            const __m256i inn1 = _mm256_mullo_epi32(_mm256_cvtepu16_epi32(c_hi), v_t16);
            const __m256i f0 = _mm256_cvtepu16_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(fp)));
            const __m256i f1 = _mm256_cvtepu16_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(fp + 8)));
            const __m256i st0 = _mm256_srli_epi32(_mm256_add_epi32(_mm256_add_epi32(v_acc0, v_2048), inn0), 12);
            const __m256i st1 = _mm256_srli_epi32(_mm256_add_epi32(_mm256_add_epi32(v_acc1, v_2048), inn1), 12);
            const __m256i ov0 = _mm256_srli_epi32(_mm256_add_epi32(_mm256_add_epi32(_mm256_srli_epi32(_mm256_add_epi32(st0, v_3), 4), v_1), f0), 1);
            const __m256i ov1 = _mm256_srli_epi32(_mm256_add_epi32(_mm256_add_epi32(_mm256_srli_epi32(_mm256_add_epi32(st1, v_3), 4), v_1), f1), 1);
            const __m256i p16 = _mm256_permute4x64_epi64(_mm256_packus_epi32(ov0, ov1), 0xD8);
            out_lo = _mm256_castsi256_si128(p16);
            out_hi = _mm256_extracti128_si256(p16, 1);
            v_acc0 = _mm256_add_epi32(_mm256_mullo_epi32(st0, v_q), inn0);
            v_acc1 = _mm256_add_epi32(_mm256_mullo_epi32(st1, v_q), inn1);
        };

        for (int64_t x = w - 1; x >= w_vec; --x) {
            const __m128i ca = _mm_setr_epi16(
                static_cast<int16_t>(r_ptr[0][x]), static_cast<int16_t>(r_ptr[1][x]),
                static_cast<int16_t>(r_ptr[2][x]), static_cast<int16_t>(r_ptr[3][x]),
                static_cast<int16_t>(r_ptr[4][x]), static_cast<int16_t>(r_ptr[5][x]),
                static_cast<int16_t>(r_ptr[6][x]), static_cast<int16_t>(r_ptr[7][x]));
            const __m128i cb = _mm_setr_epi16(
                static_cast<int16_t>(r_ptr[8][x]), static_cast<int16_t>(r_ptr[9][x]),
                static_cast<int16_t>(r_ptr[10][x]), static_cast<int16_t>(r_ptr[11][x]),
                static_cast<int16_t>(r_ptr[12][x]), static_cast<int16_t>(r_ptr[13][x]),
                static_cast<int16_t>(r_ptr[14][x]), static_cast<int16_t>(r_ptr[15][x]));
            __m128i oa, ob;
            bwd_step16(ca, cb, first_p + x * 16, oa, ob);
            alignas(16) uint16_t ta[8], tb[8];
            _mm_store_si128(reinterpret_cast<__m128i*>(ta), oa);
            _mm_store_si128(reinterpret_cast<__m128i*>(tb), ob);
            for (int r = 0; r < 8; ++r) {
                o_ptr[r][x] = ta[r];
                o_ptr[8 + r][x] = tb[r];
            }
        }
        for (int64_t bx = w_vec - 8; bx >= 0; bx -= 8) {
            __m128i a[8], b[8], oa[8], ob[8];
            transpose_8x8_u16(
                _mm_loadu_si128(reinterpret_cast<const __m128i*>(r_ptr[0] + bx)),
                _mm_loadu_si128(reinterpret_cast<const __m128i*>(r_ptr[1] + bx)),
                _mm_loadu_si128(reinterpret_cast<const __m128i*>(r_ptr[2] + bx)),
                _mm_loadu_si128(reinterpret_cast<const __m128i*>(r_ptr[3] + bx)),
                _mm_loadu_si128(reinterpret_cast<const __m128i*>(r_ptr[4] + bx)),
                _mm_loadu_si128(reinterpret_cast<const __m128i*>(r_ptr[5] + bx)),
                _mm_loadu_si128(reinterpret_cast<const __m128i*>(r_ptr[6] + bx)),
                _mm_loadu_si128(reinterpret_cast<const __m128i*>(r_ptr[7] + bx)),
                a[0], a[1], a[2], a[3], a[4], a[5], a[6], a[7]);
            transpose_8x8_u16(
                _mm_loadu_si128(reinterpret_cast<const __m128i*>(r_ptr[8] + bx)),
                _mm_loadu_si128(reinterpret_cast<const __m128i*>(r_ptr[9] + bx)),
                _mm_loadu_si128(reinterpret_cast<const __m128i*>(r_ptr[10] + bx)),
                _mm_loadu_si128(reinterpret_cast<const __m128i*>(r_ptr[11] + bx)),
                _mm_loadu_si128(reinterpret_cast<const __m128i*>(r_ptr[12] + bx)),
                _mm_loadu_si128(reinterpret_cast<const __m128i*>(r_ptr[13] + bx)),
                _mm_loadu_si128(reinterpret_cast<const __m128i*>(r_ptr[14] + bx)),
                _mm_loadu_si128(reinterpret_cast<const __m128i*>(r_ptr[15] + bx)),
                b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]);
            for (int k = 7; k >= 0; --k) {
                bwd_step16(a[k], b[k], first_p + (bx + k) * 16, oa[k], ob[k]);
            }
            __m128i ra0, ra1, ra2, ra3, ra4, ra5, ra6, ra7;
            transpose_8x8_u16(oa[0], oa[1], oa[2], oa[3], oa[4], oa[5], oa[6], oa[7],
                              ra0, ra1, ra2, ra3, ra4, ra5, ra6, ra7);
            _mm_storeu_si128(reinterpret_cast<__m128i*>(o_ptr[0] + bx), ra0);
            _mm_storeu_si128(reinterpret_cast<__m128i*>(o_ptr[1] + bx), ra1);
            _mm_storeu_si128(reinterpret_cast<__m128i*>(o_ptr[2] + bx), ra2);
            _mm_storeu_si128(reinterpret_cast<__m128i*>(o_ptr[3] + bx), ra3);
            _mm_storeu_si128(reinterpret_cast<__m128i*>(o_ptr[4] + bx), ra4);
            _mm_storeu_si128(reinterpret_cast<__m128i*>(o_ptr[5] + bx), ra5);
            _mm_storeu_si128(reinterpret_cast<__m128i*>(o_ptr[6] + bx), ra6);
            _mm_storeu_si128(reinterpret_cast<__m128i*>(o_ptr[7] + bx), ra7);

            __m128i rb0, rb1, rb2, rb3, rb4, rb5, rb6, rb7;
            transpose_8x8_u16(ob[0], ob[1], ob[2], ob[3], ob[4], ob[5], ob[6], ob[7],
                              rb0, rb1, rb2, rb3, rb4, rb5, rb6, rb7);
            _mm_storeu_si128(reinterpret_cast<__m128i*>(o_ptr[8] + bx), rb0);
            _mm_storeu_si128(reinterpret_cast<__m128i*>(o_ptr[9] + bx), rb1);
            _mm_storeu_si128(reinterpret_cast<__m128i*>(o_ptr[10] + bx), rb2);
            _mm_storeu_si128(reinterpret_cast<__m128i*>(o_ptr[11] + bx), rb3);
            _mm_storeu_si128(reinterpret_cast<__m128i*>(o_ptr[12] + bx), rb4);
            _mm_storeu_si128(reinterpret_cast<__m128i*>(o_ptr[13] + bx), rb5);
            _mm_storeu_si128(reinterpret_cast<__m128i*>(o_ptr[14] + bx), rb6);
            _mm_storeu_si128(reinterpret_cast<__m128i*>(o_ptr[15] + bx), rb7);
        }
    }

    for (; y + 8 <= stop; y += 8) {
        const uint16_t* r_ptr[8];
        uint16_t* o_ptr[8];
        alignas(32) uint32_t init_acc[8];
        for (int r = 0; r < 8; ++r) {
            r_ptr[r] = src + (y + r) * src_sy;
            o_ptr[r] = out + (y + r) * out_sy;
            const uint64_t s = sum_u16_row_avx2(r_ptr[r], cnt);
            init_acc[r] = static_cast<uint32_t>(
                (((s << 4u) / static_cast<uint64_t>(cnt)) * t_plus_q) & 0xffffffffu);
        }
        __m256i v_acc = _mm256_load_si256(reinterpret_cast<const __m256i*>(init_acc));
        uint16_t* first_p = tl_first.data();

        auto fwd_step8 = [&](__m128i col, uint16_t* fp) {
            const __m256i inn = _mm256_mullo_epi32(_mm256_cvtepu16_epi32(col), v_t16);
            const __m256i st = _mm256_srli_epi32(_mm256_add_epi32(_mm256_add_epi32(v_acc, v_2048), inn), 12);
            const __m256i fv = _mm256_srli_epi32(_mm256_add_epi32(st, v_4), 4);
            const __m256i p16 = _mm256_permute4x64_epi64(_mm256_packus_epi32(fv, fv), 0xD8);
            _mm_storeu_si128(reinterpret_cast<__m128i*>(fp), _mm256_castsi256_si128(p16));
            v_acc = _mm256_add_epi32(_mm256_mullo_epi32(st, v_q), inn);
        };

        for (int64_t x = 0; x < w_vec; x += 8) {
            __m128i a[8];
            transpose_8x8_u16(
                _mm_loadu_si128(reinterpret_cast<const __m128i*>(r_ptr[0] + x)),
                _mm_loadu_si128(reinterpret_cast<const __m128i*>(r_ptr[1] + x)),
                _mm_loadu_si128(reinterpret_cast<const __m128i*>(r_ptr[2] + x)),
                _mm_loadu_si128(reinterpret_cast<const __m128i*>(r_ptr[3] + x)),
                _mm_loadu_si128(reinterpret_cast<const __m128i*>(r_ptr[4] + x)),
                _mm_loadu_si128(reinterpret_cast<const __m128i*>(r_ptr[5] + x)),
                _mm_loadu_si128(reinterpret_cast<const __m128i*>(r_ptr[6] + x)),
                _mm_loadu_si128(reinterpret_cast<const __m128i*>(r_ptr[7] + x)),
                a[0], a[1], a[2], a[3], a[4], a[5], a[6], a[7]);
            for (int k = 0; k < 8; ++k) {
                fwd_step8(a[k], first_p + (x + k) * 8);
            }
        }
        for (int64_t x = w_vec; x < w; ++x) {
            const __m128i ca = _mm_setr_epi16(
                static_cast<int16_t>(r_ptr[0][x]), static_cast<int16_t>(r_ptr[1][x]),
                static_cast<int16_t>(r_ptr[2][x]), static_cast<int16_t>(r_ptr[3][x]),
                static_cast<int16_t>(r_ptr[4][x]), static_cast<int16_t>(r_ptr[5][x]),
                static_cast<int16_t>(r_ptr[6][x]), static_cast<int16_t>(r_ptr[7][x]));
            fwd_step8(ca, first_p + x * 8);
        }

        const __m256i last_f = _mm256_cvtepu16_epi32(
            _mm_loadu_si128(reinterpret_cast<const __m128i*>(first_p + (w - 1) * 8)));
        v_acc = _mm256_mullo_epi32(_mm256_slli_epi32(last_f, 4), v_tpq);

        auto bwd_step8 = [&](__m128i col, const uint16_t* fp) -> __m128i {
            const __m256i inn = _mm256_mullo_epi32(_mm256_cvtepu16_epi32(col), v_t16);
            const __m256i f32 = _mm256_cvtepu16_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(fp)));
            const __m256i st = _mm256_srli_epi32(_mm256_add_epi32(_mm256_add_epi32(v_acc, v_2048), inn), 12);
            const __m256i term = _mm256_srli_epi32(_mm256_add_epi32(st, v_3), 4);
            const __m256i ov = _mm256_srli_epi32(_mm256_add_epi32(_mm256_add_epi32(term, v_1), f32), 1);
            const __m256i p16 = _mm256_permute4x64_epi64(_mm256_packus_epi32(ov, ov), 0xD8);
            v_acc = _mm256_add_epi32(_mm256_mullo_epi32(st, v_q), inn);
            return _mm256_castsi256_si128(p16);
        };

        for (int64_t x = w - 1; x >= w_vec; --x) {
            const __m128i ca = _mm_setr_epi16(
                static_cast<int16_t>(r_ptr[0][x]), static_cast<int16_t>(r_ptr[1][x]),
                static_cast<int16_t>(r_ptr[2][x]), static_cast<int16_t>(r_ptr[3][x]),
                static_cast<int16_t>(r_ptr[4][x]), static_cast<int16_t>(r_ptr[5][x]),
                static_cast<int16_t>(r_ptr[6][x]), static_cast<int16_t>(r_ptr[7][x]));
            const __m128i oa = bwd_step8(ca, first_p + x * 8);
            alignas(16) uint16_t ta[8];
            _mm_store_si128(reinterpret_cast<__m128i*>(ta), oa);
            for (int r = 0; r < 8; ++r) {
                o_ptr[r][x] = ta[r];
            }
        }
        for (int64_t bx = w_vec - 8; bx >= 0; bx -= 8) {
            __m128i a[8], oa[8];
            transpose_8x8_u16(
                _mm_loadu_si128(reinterpret_cast<const __m128i*>(r_ptr[0] + bx)),
                _mm_loadu_si128(reinterpret_cast<const __m128i*>(r_ptr[1] + bx)),
                _mm_loadu_si128(reinterpret_cast<const __m128i*>(r_ptr[2] + bx)),
                _mm_loadu_si128(reinterpret_cast<const __m128i*>(r_ptr[3] + bx)),
                _mm_loadu_si128(reinterpret_cast<const __m128i*>(r_ptr[4] + bx)),
                _mm_loadu_si128(reinterpret_cast<const __m128i*>(r_ptr[5] + bx)),
                _mm_loadu_si128(reinterpret_cast<const __m128i*>(r_ptr[6] + bx)),
                _mm_loadu_si128(reinterpret_cast<const __m128i*>(r_ptr[7] + bx)),
                a[0], a[1], a[2], a[3], a[4], a[5], a[6], a[7]);
            for (int k = 7; k >= 0; --k) {
                oa[k] = bwd_step8(a[k], first_p + (bx + k) * 8);
            }
            __m128i r0, r1, r2, r3, r4, r5, r6, r7;
            transpose_8x8_u16(oa[0], oa[1], oa[2], oa[3], oa[4], oa[5], oa[6], oa[7],
                              r0, r1, r2, r3, r4, r5, r6, r7);
            _mm_storeu_si128(reinterpret_cast<__m128i*>(o_ptr[0] + bx), r0);
            _mm_storeu_si128(reinterpret_cast<__m128i*>(o_ptr[1] + bx), r1);
            _mm_storeu_si128(reinterpret_cast<__m128i*>(o_ptr[2] + bx), r2);
            _mm_storeu_si128(reinterpret_cast<__m128i*>(o_ptr[3] + bx), r3);
            _mm_storeu_si128(reinterpret_cast<__m128i*>(o_ptr[4] + bx), r4);
            _mm_storeu_si128(reinterpret_cast<__m128i*>(o_ptr[5] + bx), r5);
            _mm_storeu_si128(reinterpret_cast<__m128i*>(o_ptr[6] + bx), r6);
            _mm_storeu_si128(reinterpret_cast<__m128i*>(o_ptr[7] + bx), r7);
        }
    }

    for (; y < stop; ++y) {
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
            tl_first[x] = static_cast<uint16_t>((st + 4u) >> 4u);
            acc = st * q + inn;
        }
        acc = (static_cast<uint32_t>(tl_first[w - 1]) << 4u) * t_plus_q;
        for (int64_t x = w - 1; x >= 0; --x) {
            const uint32_t inn = static_cast<uint32_t>(sr[x]) * t16;
            const uint32_t st = (acc + 2048u + inn) >> 12u;
            orow[x] = static_cast<uint16_t>((((st + 3u) >> 4u) + 1u + static_cast<uint32_t>(tl_first[x])) >> 1u);
            acc = st * q + inn;
        }
    }
}

void depth_axis_iir_x_guided_avx2(
    const uint16_t* src, int64_t src_sy,
    const uint16_t* guide, int64_t guide_sy,
    uint16_t* out, int64_t out_sy,
    int64_t start, int64_t stop, int64_t w, int64_t cnt,
    uint32_t tm, uint32_t tl
) {
    auto& scratch = thread_scratch<DepthSimdScratch>();
    auto& tl_src = scratch.source;
    auto& tl_guide = scratch.guide;
    auto& tl_out = scratch.output;
    auto& tl_first = scratch.first_u32;
    const size_t need = static_cast<size_t>(w) * 8;
    if (tl_src.size() < need) tl_src.resize(need);
    if (tl_guide.size() < need) tl_guide.resize(need);
    if (tl_out.size() < need) tl_out.resize(need);
    if (tl_first.size() < need) tl_first.resize(need);

    const __m256i v_65536 = _mm256_set1_epi32(65536);
    const __m256i v_4096 = _mm256_set1_epi32(4096);
    const __m256i v_2048 = _mm256_set1_epi32(2048);
    const __m256i v_tl = _mm256_set1_epi32(static_cast<int32_t>(tl));
    const __m256i v_tm = _mm256_set1_epi32(static_cast<int32_t>(tm));
    const __m256i v_4 = _mm256_set1_epi32(4);
    const __m256i v_3 = _mm256_set1_epi32(3);
    const __m256i v_1 = _mm256_set1_epi32(1);

    int64_t y = start;
    for (; y + 8 <= stop; y += 8) {
        transpose_8rows_to_cols(src, src_sy, y, w, tl_src.data());
        transpose_8rows_to_cols(guide, guide_sy, y, w, tl_guide.data());

        uint64_t sums[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        for (int64_t x = 0; x < cnt; ++x) {
            const uint16_t* p = tl_src.data() + x * 8;
            for (int r = 0; r < 8; ++r) {
                sums[r] += p[r];
            }
        }
        alignas(32) uint32_t init_acc[8];
        for (int r = 0; r < 8; ++r) {
            init_acc[r] = static_cast<uint32_t>((sums[r] << 4u) / static_cast<uint64_t>(cnt));
        }
        __m256i v_acc = _mm256_load_si256(reinterpret_cast<const __m256i*>(init_acc));

        const uint16_t* sp = tl_src.data();
        const uint16_t* gp = tl_guide.data();
        uint32_t* fp = tl_first.data();
        uint16_t* op = tl_out.data();

        __m256i v_prev = _mm256_cvtepu16_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(sp)));
        {
            const __m256i s = _mm256_cvtepu16_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(gp)));
            const __m256i amt = _mm256_srli_epi32(
                _mm256_add_epi32(_mm256_mullo_epi32(_mm256_sub_epi32(v_65536, s), v_tl),
                                 _mm256_mullo_epi32(s, v_tm)), 16);
            const __m256i coef = _mm256_sub_epi32(v_4096, _mm256_slli_epi32(amt, 1));
            const __m256i num = _mm256_add_epi32(
                _mm256_add_epi32(_mm256_mullo_epi32(coef, v_acc), v_2048),
                _mm256_mullo_epi32(_mm256_add_epi32(v_prev, v_prev), _mm256_slli_epi32(amt, 4)));
            v_acc = _mm256_srli_epi32(num, 12);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(fp), _mm256_srli_epi32(_mm256_add_epi32(v_acc, v_4), 4));
        }
        for (int64_t x = 1; x < w; ++x) {
            const __m256i v = _mm256_cvtepu16_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(sp + x * 8)));
            const __m256i s = _mm256_cvtepu16_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(gp + x * 8)));
            const __m256i amt = _mm256_srli_epi32(
                _mm256_add_epi32(_mm256_mullo_epi32(_mm256_sub_epi32(v_65536, s), v_tl),
                                 _mm256_mullo_epi32(s, v_tm)), 16);
            const __m256i coef = _mm256_sub_epi32(v_4096, _mm256_slli_epi32(amt, 1));
            const __m256i num = _mm256_add_epi32(
                _mm256_add_epi32(_mm256_mullo_epi32(coef, v_acc), v_2048),
                _mm256_mullo_epi32(_mm256_add_epi32(v, v_prev), _mm256_slli_epi32(amt, 4)));
            v_acc = _mm256_srli_epi32(num, 12);
            v_prev = v;
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(fp + x * 8), _mm256_srli_epi32(_mm256_add_epi32(v_acc, v_4), 4));
        }

        {
            const int64_t xt = w - 1;
            const __m256i f = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(fp + xt * 8));
            v_acc = _mm256_slli_epi32(f, 4);
            const __m256i v = _mm256_cvtepu16_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(sp + xt * 8)));
            const __m256i s = _mm256_cvtepu16_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(gp + xt * 8)));
            const __m256i amt = _mm256_srli_epi32(
                _mm256_add_epi32(_mm256_mullo_epi32(_mm256_sub_epi32(v_65536, s), v_tl),
                                 _mm256_mullo_epi32(s, v_tm)), 16);
            const __m256i coef = _mm256_sub_epi32(v_4096, _mm256_slli_epi32(amt, 1));
            const __m256i num = _mm256_add_epi32(
                _mm256_add_epi32(_mm256_mullo_epi32(coef, v_acc), v_2048),
                _mm256_mullo_epi32(_mm256_add_epi32(v, f), _mm256_slli_epi32(amt, 4)));
            v_acc = _mm256_srli_epi32(num, 12);
            v_prev = v;
            const __m256i ov = _mm256_srli_epi32(
                _mm256_add_epi32(_mm256_add_epi32(_mm256_srli_epi32(_mm256_add_epi32(v_acc, v_3), 4), v_1), f), 1);
            const __m256i p16 = _mm256_permute4x64_epi64(_mm256_packus_epi32(ov, ov), 0xD8);
            _mm_storeu_si128(reinterpret_cast<__m128i*>(op + xt * 8), _mm256_castsi256_si128(p16));
        }
        for (int64_t x = w - 2; x >= 0; --x) {
            const __m256i v = _mm256_cvtepu16_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(sp + x * 8)));
            const __m256i s = _mm256_cvtepu16_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(gp + x * 8)));
            const __m256i f = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(fp + x * 8));
            const __m256i amt = _mm256_srli_epi32(
                _mm256_add_epi32(_mm256_mullo_epi32(_mm256_sub_epi32(v_65536, s), v_tl),
                                 _mm256_mullo_epi32(s, v_tm)), 16);
            const __m256i coef = _mm256_sub_epi32(v_4096, _mm256_slli_epi32(amt, 1));
            const __m256i num = _mm256_add_epi32(
                _mm256_add_epi32(_mm256_mullo_epi32(coef, v_acc), v_2048),
                _mm256_mullo_epi32(_mm256_add_epi32(v, v_prev), _mm256_slli_epi32(amt, 4)));
            v_acc = _mm256_srli_epi32(num, 12);
            v_prev = v;
            const __m256i ov = _mm256_srli_epi32(
                _mm256_add_epi32(_mm256_add_epi32(_mm256_srli_epi32(_mm256_add_epi32(v_acc, v_3), 4), v_1), f), 1);
            const __m256i p16 = _mm256_permute4x64_epi64(_mm256_packus_epi32(ov, ov), 0xD8);
            _mm_storeu_si128(reinterpret_cast<__m128i*>(op + x * 8), _mm256_castsi256_si128(p16));
        }

        transpose_cols_to_8rows(op, out, out_sy, y, w);
    }

    for (; y < stop; ++y) {
        const uint16_t* sr = src + y * src_sy;
        const uint16_t* gr = guide + y * guide_sy;
        uint16_t* orow = out + y * out_sy;
        uint64_t sum = 0;
        for (int64_t x = 0; x < cnt; ++x) {
            sum += sr[x];
        }
        uint32_t acc = static_cast<uint32_t>((sum << 4u) / static_cast<uint64_t>(cnt));
        {
            const uint32_t v = sr[0], s = gr[0];
            const uint32_t amt = ((65536u - s) * tl + s * tm) >> 16u;
            const uint32_t st = ((4096u - 2u * amt) * acc + 2048u + (v + v) * (amt << 4u)) >> 12u;
            acc = st;
            tl_first[0] = (st + 4u) >> 4u;
        }
        for (int64_t x = 1; x < w; ++x) {
            const uint32_t v = sr[x], p = sr[x - 1], s = gr[x];
            const uint32_t amt = ((65536u - s) * tl + s * tm) >> 16u;
            const uint32_t st = ((4096u - 2u * amt) * acc + 2048u + (v + p) * (amt << 4u)) >> 12u;
            acc = st;
            tl_first[x] = (st + 4u) >> 4u;
        }
        acc = tl_first[w - 1] << 4u;
        {
            const int64_t x = w - 1;
            const uint32_t v = sr[x], p = tl_first[x], s = gr[x];
            const uint32_t amt = ((65536u - s) * tl + s * tm) >> 16u;
            const uint32_t st = ((4096u - 2u * amt) * acc + 2048u + (v + p) * (amt << 4u)) >> 12u;
            acc = st;
            orow[x] = static_cast<uint16_t>((((st + 3u) >> 4u) + 1u + p) >> 1u);
        }
        for (int64_t x = w - 2; x >= 0; --x) {
            const uint32_t v = sr[x], p = sr[x + 1], s = gr[x];
            const uint32_t amt = ((65536u - s) * tl + s * tm) >> 16u;
            const uint32_t st = ((4096u - 2u * amt) * acc + 2048u + (v + p) * (amt << 4u)) >> 12u;
            acc = st;
            orow[x] = static_cast<uint16_t>((((st + 3u) >> 4u) + 1u + tl_first[x]) >> 1u);
        }
    }
}

void burt_laplacian_row_i32_avx2(
    const int32_t* gray_row, const int32_t* r0, const int32_t* r1,
    int32_t* out_row, int64_t width, int64_t fine_width, int32_t wy0, int32_t wy1
) {
    const int64_t left0 = static_cast<int64_t>(r0[0]) * wy0 + static_cast<int64_t>(r1[0]) * wy1;
    out_row[0] = static_cast<int32_t>(std::abs(static_cast<int64_t>(gray_row[0]) * 16 - left0 * 4));

    const __m256i v_wy0 = _mm256_set1_epi32(wy0);
    const __m256i v_wy1 = _mm256_set1_epi32(wy1);
    const __m256i v_3 = _mm256_set1_epi32(3);
    const __m256i v_wide = _mm256_set1_epi32(~((1 << 27) - 1));

    int64_t x = 1;
    for (; x + 8 <= width; x += 8) {
        const __m256i l0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(r0 + x - 1));
        const __m256i l1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(r1 + x - 1));
        const __m256i rt0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(r0 + x));
        const __m256i rt1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(r1 + x));
        const int64_t odd = 2 * x - 1;
        const __m256i g0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(gray_row + odd));
        const __m256i g1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(gray_row + odd + 8));
        const __m256i inputs = _mm256_or_si256(
            _mm256_or_si256(_mm256_or_si256(l0, l1), _mm256_or_si256(rt0, rt1)),
            _mm256_or_si256(g0, g1));
        if (!_mm256_testz_si256(inputs, v_wide)) {
            break;
        }
        const __m256i v_left = _mm256_add_epi32(_mm256_mullo_epi32(l0, v_wy0), _mm256_mullo_epi32(l1, v_wy1));
        const __m256i v_right = _mm256_add_epi32(_mm256_mullo_epi32(rt0, v_wy0), _mm256_mullo_epi32(rt1, v_wy1));
        const __m256i exp_odd = _mm256_add_epi32(_mm256_mullo_epi32(v_left, v_3), v_right);
        const __m256i exp_evn = _mm256_add_epi32(v_left, _mm256_mullo_epi32(v_right, v_3));

        const __m256 p0 = _mm256_castsi256_ps(g0);
        const __m256 p1 = _mm256_castsi256_ps(g1);
        const __m256i g_odd = _mm256_permute4x64_epi64(_mm256_castps_si256(_mm256_shuffle_ps(p0, p1, 0x88)), 0xD8);
        const __m256i g_evn = _mm256_permute4x64_epi64(_mm256_castps_si256(_mm256_shuffle_ps(p0, p1, 0xDD)), 0xD8);

        const __m256i d_odd = _mm256_abs_epi32(_mm256_sub_epi32(_mm256_slli_epi32(g_odd, 4), exp_odd));
        const __m256i d_evn = _mm256_abs_epi32(_mm256_sub_epi32(_mm256_slli_epi32(g_evn, 4), exp_evn));

        const __m256i u0 = _mm256_unpacklo_epi32(d_odd, d_evn);
        const __m256i u1 = _mm256_unpackhi_epi32(d_odd, d_evn);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(out_row + odd), _mm256_permute2x128_si256(u0, u1, 0x20));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(out_row + odd + 8), _mm256_permute2x128_si256(u0, u1, 0x31));
    }

    int64_t left = static_cast<int64_t>(r0[x - 1]) * wy0 + static_cast<int64_t>(r1[x - 1]) * wy1;
    for (; x < width; ++x) {
        const int64_t right = static_cast<int64_t>(r0[x]) * wy0 + static_cast<int64_t>(r1[x]) * wy1;
        const int64_t odd = 2 * x - 1;
        out_row[odd] = static_cast<int32_t>(std::abs(static_cast<int64_t>(gray_row[odd]) * 16 - (3 * left + right)));
        out_row[odd + 1] = static_cast<int32_t>(std::abs(static_cast<int64_t>(gray_row[odd + 1]) * 16 - (left + 3 * right)));
        left = right;
    }
    if (fine_width % 2 == 0) {
        out_row[fine_width - 1] = static_cast<int32_t>(
            std::abs(static_cast<int64_t>(gray_row[fine_width - 1]) * 16 - left * 4));
    }
}

void select_a_blend_pair_i32_avx2(
    const int32_t* r0, const int32_t* r1, uint32_t* dst,
    int64_t count, uint32_t wy0, uint32_t wy1
) {
    const __m256i v0 = _mm256_set1_epi32(static_cast<int32_t>(wy0));
    const __m256i v1 = _mm256_set1_epi32(static_cast<int32_t>(wy1));
    int64_t x = 0;
    for (; x + 8 <= count; x += 8) {
        const __m256i a = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(r0 + x));
        const __m256i b = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(r1 + x));
        const __m256i r = _mm256_add_epi32(_mm256_mullo_epi32(a, v0), _mm256_mullo_epi32(b, v1));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + x), r);
    }
    for (; x < count; ++x) {
        dst[x] = static_cast<uint32_t>(r0[x]) * wy0 + static_cast<uint32_t>(r1[x]) * wy1;
    }
}

int select_a_with_bg_packed_row_avx2(
    int32_t* b_row, const int32_t* response, int64_t width,
    const void* irow, bool src_u8, void* orow, bool dst_u16,
    int64_t is1, int64_t is2, int64_t os1, int64_t os2,
    float* bg_row, uint32_t* st_row,
    int64_t scale, bool first, int state
) {
    if (dst_u16) {
        const int64_t done = select_a_with_bg_columns8(
            b_row, response, width, irow, src_u8, static_cast<uint16_t*>(orow),
            is1, is2, os1, os2, bg_row, st_row, scale, first, &state);
        if (done == width) {
            return state;
        }
        b_row += done;
        response += done;
        width -= done;
        bg_row += 5 * done;
        st_row += 5 * done;
        irow = static_cast<const char*>(irow) + done * is1 * (src_u8 ? 1 : 2);
        orow = static_cast<char*>(orow) + done * os1 * 2;
    }
    if (src_u8 && dst_u16) {
        return select_a_with_bg_row_impl<uint8_t, uint16_t>(
            b_row, response, width, static_cast<const uint8_t*>(irow), static_cast<uint16_t*>(orow),
            is1, is2, os1, os2, bg_row, st_row, scale, first, state);
    }
    if (src_u8 && !dst_u16) {
        return select_a_with_bg_row_impl<uint8_t, int32_t>(
            b_row, response, width, static_cast<const uint8_t*>(irow), static_cast<int32_t*>(orow),
            is1, is2, os1, os2, bg_row, st_row, scale, first, state);
    }
    if (!src_u8 && dst_u16) {
        return select_a_with_bg_row_impl<uint16_t, uint16_t>(
            b_row, response, width, static_cast<const uint16_t*>(irow), static_cast<uint16_t*>(orow),
            is1, is2, os1, os2, bg_row, st_row, scale, first, state);
    }
    return select_a_with_bg_row_impl<uint16_t, int32_t>(
        b_row, response, width, static_cast<const uint16_t*>(irow), static_cast<int32_t*>(orow),
        is1, is2, os1, os2, bg_row, st_row, scale, first, state);
}

namespace {

inline void lanczos_transpose8(__m256& r0, __m256& r1, __m256& r2, __m256& r3,
                               __m256& r4, __m256& r5, __m256& r6, __m256& r7) {
    const __m256 t0 = _mm256_unpacklo_ps(r0, r1), t1 = _mm256_unpackhi_ps(r0, r1);
    const __m256 t2 = _mm256_unpacklo_ps(r2, r3), t3 = _mm256_unpackhi_ps(r2, r3);
    const __m256 t4 = _mm256_unpacklo_ps(r4, r5), t5 = _mm256_unpackhi_ps(r4, r5);
    const __m256 t6 = _mm256_unpacklo_ps(r6, r7), t7 = _mm256_unpackhi_ps(r6, r7);
    const __m256 u0 = _mm256_shuffle_ps(t0, t2, 0x44), u1 = _mm256_shuffle_ps(t0, t2, 0xEE);
    const __m256 u2 = _mm256_shuffle_ps(t1, t3, 0x44), u3 = _mm256_shuffle_ps(t1, t3, 0xEE);
    const __m256 u4 = _mm256_shuffle_ps(t4, t6, 0x44), u5 = _mm256_shuffle_ps(t4, t6, 0xEE);
    const __m256 u6 = _mm256_shuffle_ps(t5, t7, 0x44), u7 = _mm256_shuffle_ps(t5, t7, 0xEE);
    r0 = _mm256_permute2f128_ps(u0, u4, 0x20); r1 = _mm256_permute2f128_ps(u1, u5, 0x20);
    r2 = _mm256_permute2f128_ps(u2, u6, 0x20); r3 = _mm256_permute2f128_ps(u3, u7, 0x20);
    r4 = _mm256_permute2f128_ps(u0, u4, 0x31); r5 = _mm256_permute2f128_ps(u1, u5, 0x31);
    r6 = _mm256_permute2f128_ps(u2, u6, 0x31); r7 = _mm256_permute2f128_ps(u3, u7, 0x31);
}

inline __m256 lanczos_u16x8(const uint16_t* p) {
    return _mm256_cvtepi32_ps(_mm256_cvtepu16_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(p))));
}

inline void lanczos_load_c3x8(const uint16_t* p, __m256& c0, __m256& c1, __m256& c2) {
    const __m256 v0 = lanczos_u16x8(p), v1 = lanczos_u16x8(p + 8), v2 = lanczos_u16x8(p + 16);
    c0 = _mm256_permutevar8x32_ps(_mm256_blend_ps(_mm256_blend_ps(v0, v1, 0x92), v2, 0x24),
                                  _mm256_setr_epi32(0, 3, 6, 1, 4, 7, 2, 5));
    c1 = _mm256_permutevar8x32_ps(_mm256_blend_ps(_mm256_blend_ps(v0, v1, 0x24), v2, 0x49),
                                  _mm256_setr_epi32(1, 4, 7, 2, 5, 0, 3, 6));
    c2 = _mm256_permutevar8x32_ps(_mm256_blend_ps(_mm256_blend_ps(v0, v1, 0x49), v2, 0x92),
                                  _mm256_setr_epi32(2, 5, 0, 3, 6, 1, 4, 7));
}

inline __m256 lanczos_row_sums(__m256* p) {
    lanczos_transpose8(p[0], p[1], p[2], p[3], p[4], p[5], p[6], p[7]);
    __m256 a = _mm256_add_ps(p[0], p[1]);
    for (int c = 2; c < 8; ++c) a = _mm256_add_ps(a, p[c]);
    return a;
}

template <bool HasGain, bool NormalizeGain>
inline __m256i lanczos_finish8(__m256* q, float gain) {
    lanczos_transpose8(q[0], q[1], q[2], q[3], q[4], q[5], q[6], q[7]);
    __m256 sum = _mm256_add_ps(_mm256_setzero_ps(), q[0]);
    for (int r = 1; r < 8; ++r) sum = _mm256_add_ps(sum, q[r]);
    __m256i v = _mm256_cvtps_epi32(sum);
    v = _mm256_min_epi32(_mm256_max_epi32(v, _mm256_setzero_si256()), _mm256_set1_epi32(65535));
    if constexpr (HasGain) {
        if constexpr (NormalizeGain) {
            const __m256 zero = _mm256_setzero_ps();
            const __m256 v255 = _mm256_set1_ps(255.0f);
            const __m256 kTo255 = _mm256_set1_ps(static_cast<float>(255.0 / 65535.0));
            const __m256 kTo65535 = _mm256_set1_ps(static_cast<float>(65535.0 / 255.0));
            const __m256 norm = _mm256_mul_ps(_mm256_cvtepi32_ps(v), kTo255);
            const __m256 adj = _mm256_min_ps(
                _mm256_max_ps(_mm256_mul_ps(norm, _mm256_set1_ps(gain)), zero), v255);
            const __m256 out = _mm256_min_ps(
                _mm256_max_ps(
                    _mm256_round_ps(_mm256_mul_ps(adj, kTo65535),
                                    _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC),
                    zero),
                _mm256_set1_ps(65535.0f));
            v = _mm256_min_epi32(_mm256_max_epi32(_mm256_cvtps_epi32(out),
                                                  _mm256_setzero_si256()),
                                 _mm256_set1_epi32(65535));
        } else {
            __m256 f = _mm256_mul_ps(_mm256_cvtepi32_ps(v), _mm256_set1_ps(gain));
            f = _mm256_min_ps(_mm256_max_ps(f, _mm256_setzero_ps()), _mm256_set1_ps(65535.0f));
            v = _mm256_cvtps_epi32(f);
            v = _mm256_min_epi32(_mm256_max_epi32(v, _mm256_setzero_si256()), _mm256_set1_epi32(65535));
        }
    }
    return v;
}

}

template <bool HasGain, bool NormalizeGain>
void lanczos4_interior_c3_u16_impl(const uint16_t* src, int64_t sstep, const int16_t* xy,
                                   const uint16_t* phase, const float* wtab, const int* idx, int n,
                                   uint16_t* out, const float* gain, bool swap_rb) {
    float g0 = 0.0f, g1 = 0.0f, g2 = 0.0f;
    if constexpr (HasGain) {
        g0 = swap_rb ? gain[2] : gain[0];
        g1 = gain[1];
        g2 = swap_rb ? gain[0] : gain[2];
    }
    for (int i0 = 0; i0 < n; i0 += 8) {
        const int m = std::min(8, n - i0);
        __m256 q0[8], q1[8], q2[8];
        for (int j = 0; j < 8; ++j) {
            if (j >= m) {
                q0[j] = q1[j] = q2[j] = _mm256_setzero_ps();
                continue;
            }
            const int x1 = idx[i0 + j];
            const uint16_t* s = src + (xy[2 * x1 + 1] - 3) * sstep + (xy[2 * x1] - 3) * 3;
            const float* w = wtab + static_cast<size_t>(phase[x1]) * 64;
            __m256 p0[8], p1[8], p2[8];
            for (int r = 0; r < 8; ++r) {
                const __m256 wr = _mm256_loadu_ps(w + r * 8);
                __m256 c0, c1, c2;
                lanczos_load_c3x8(s + r * sstep, c0, c1, c2);
                p0[r] = _mm256_mul_ps(c0, wr);
                p1[r] = _mm256_mul_ps(c1, wr);
                p2[r] = _mm256_mul_ps(c2, wr);
            }
            q0[j] = lanczos_row_sums(p0);
            q1[j] = lanczos_row_sums(p1);
            q2[j] = lanczos_row_sums(p2);
        }
        alignas(32) int32_t v0[8], v1[8], v2[8];
        _mm256_store_si256(reinterpret_cast<__m256i*>(v0), lanczos_finish8<HasGain, NormalizeGain>(q0, g0));
        _mm256_store_si256(reinterpret_cast<__m256i*>(v1), lanczos_finish8<HasGain, NormalizeGain>(q1, g1));
        _mm256_store_si256(reinterpret_cast<__m256i*>(v2), lanczos_finish8<HasGain, NormalizeGain>(q2, g2));
        for (int j = 0; j < m; ++j) {
            uint16_t* d = out + static_cast<int64_t>(idx[i0 + j]) * 3;
            d[0] = static_cast<uint16_t>(swap_rb ? v2[j] : v0[j]);
            d[1] = static_cast<uint16_t>(v1[j]);
            d[2] = static_cast<uint16_t>(swap_rb ? v0[j] : v2[j]);
        }
    }
}

void lanczos4_interior_c3_u16_avx2(const uint16_t* src, int64_t sstep, const int16_t* xy,
                                   const uint16_t* phase, const float* wtab, const int* idx, int n,
                                   uint16_t* out, const float* gain, bool normalize_gain, bool swap_rb) {
    if (gain) {
        if (normalize_gain) {
            lanczos4_interior_c3_u16_impl<true, true>(src, sstep, xy, phase, wtab, idx, n, out, gain, swap_rb);
        } else {
            lanczos4_interior_c3_u16_impl<true, false>(src, sstep, xy, phase, wtab, idx, n, out, gain, swap_rb);
        }
    } else {
        lanczos4_interior_c3_u16_impl<false, false>(src, sstep, xy, phase, wtab, idx, n, out, nullptr, swap_rb);
    }
}

template <bool HasGain>
void lanczos4_interior_c3_u8_impl(const uint8_t* src, int64_t sstep, const int16_t* xy,
                                  const uint16_t* phase, const int16_t* wtab, const int* idx, int n,
                                  uint8_t* out, const float* gain, bool swap_rb) {
    const __m128i kHalf0 = _mm_setr_epi8(0, 3, 1, 4, 2, 5, -1, -1, 6, 9, 7, 10, 8, 11, -1, -1);
    const __m128i kHalf1 = _mm_setr_epi8(4, 7, 5, 8, 6, 9, -1, -1, 10, 13, 11, 14, 12, 15, -1, -1);
    const __m256i kWeights0 = _mm256_setr_epi8(
        0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3,
        4, 5, 6, 7, 4, 5, 6, 7, 4, 5, 6, 7, 4, 5, 6, 7);
    const __m256i kWeights1 = _mm256_setr_epi8(
        8, 9, 10, 11, 8, 9, 10, 11, 8, 9, 10, 11, 8, 9, 10, 11,
        12, 13, 14, 15, 12, 13, 14, 15, 12, 13, 14, 15, 12, 13, 14, 15);
    __m128 gvec = _mm_setzero_ps();
    if constexpr (HasGain) {
        gvec = swap_rb ? _mm_setr_ps(gain[2], gain[1], gain[0], gain[2])
                       : _mm_setr_ps(gain[0], gain[1], gain[2], gain[0]);
    }
    for (int i0 = 0; i0 < n; i0 += 8) {
        const int m = std::min(8, n - i0);
        for (int j = 0; j < m; ++j) {
            const int x1 = idx[i0 + j];
            const uint8_t* s = src + (xy[2 * x1 + 1] - 3) * sstep + (xy[2 * x1] - 3) * 3;
            const int16_t* w = wtab + static_cast<size_t>(phase[x1]) * 64;
            __m256i acc0 = _mm256_setzero_si256();
            __m256i acc1 = _mm256_setzero_si256();
            for (int ky = 0; ky < 8; ++ky) {
                const uint8_t* row = s + static_cast<int64_t>(ky) * sstep;
                const __m256i px0 = _mm256_cvtepu8_epi16(
                    _mm_shuffle_epi8(_mm_loadu_si128(reinterpret_cast<const __m128i*>(row)), kHalf0));
                const __m256i px1 = _mm256_cvtepu8_epi16(
                    _mm_shuffle_epi8(_mm_loadu_si128(reinterpret_cast<const __m128i*>(row + 8)), kHalf1));
                const __m256i wv = _mm256_broadcastsi128_si256(
                    _mm_loadu_si128(reinterpret_cast<const __m128i*>(w + ky * 8)));
                acc0 = _mm256_add_epi32(acc0, _mm256_madd_epi16(px0, _mm256_shuffle_epi8(wv, kWeights0)));
                acc1 = _mm256_add_epi32(acc1, _mm256_madd_epi16(px1, _mm256_shuffle_epi8(wv, kWeights1)));
            }
            const __m256i merged = _mm256_add_epi32(acc0, acc1);
            const __m128i sum = _mm_add_epi32(_mm256_castsi256_si128(merged),
                                              _mm256_extracti128_si256(merged, 1));
            __m128i q = _mm_srai_epi32(_mm_add_epi32(sum, _mm_set1_epi32(16384)), 15);
            if constexpr (HasGain) {
                q = _mm_min_epi32(_mm_max_epi32(q, _mm_setzero_si128()), _mm_set1_epi32(255));
                __m128 f = _mm_mul_ps(_mm_cvtepi32_ps(q), gvec);
                f = _mm_min_ps(_mm_max_ps(f, _mm_setzero_ps()), _mm_set1_ps(255.0f));
                q = _mm_min_epi32(_mm_max_epi32(_mm_cvtps_epi32(f), _mm_setzero_si128()),
                                  _mm_set1_epi32(255));
            }
            const __m128i p16 = _mm_packs_epi32(q, q);
            const __m128i packed = _mm_packus_epi16(p16, p16);
            const uint32_t v = static_cast<uint32_t>(_mm_cvtsi128_si32(packed));
            uint8_t* d = out + static_cast<int64_t>(x1) * 3;
            d[0] = static_cast<uint8_t>((swap_rb ? (v >> 16) : v) & 0xFFu);
            d[1] = static_cast<uint8_t>((v >> 8) & 0xFFu);
            d[2] = static_cast<uint8_t>((swap_rb ? v : (v >> 16)) & 0xFFu);
        }
    }
}

void lanczos4_interior_c3_u8_avx2(const uint8_t* src, int64_t sstep, const int16_t* xy,
                                   const uint16_t* phase, const int16_t* wtab, const int* idx, int n,
                                   uint8_t* out, const float* gain, bool swap_rb) {
    if (gain) {
        lanczos4_interior_c3_u8_impl<true>(src, sstep, xy, phase, wtab, idx, n, out, gain, swap_rb);
    } else {
        lanczos4_interior_c3_u8_impl<false>(src, sstep, xy, phase, wtab, idx, n, out, nullptr, swap_rb);
    }
}

namespace {

constexpr int kStripBands = 4;
constexpr int kStripColumns = 256;
constexpr int kStripPlaneFloats = kStripColumns * 8;

struct LanczosStripScratch {
    std::vector<float> raw;

    float* aligned() {
        const size_t need = static_cast<size_t>(kStripBands) * 3 * kStripPlaneFloats + 8;
        if (raw.size() < need) {
            raw.resize(need);
        }
        uintptr_t addr = reinterpret_cast<uintptr_t>(raw.data());
        addr = (addr + 31u) & ~uintptr_t{31};
        return reinterpret_cast<float*>(addr);
    }
};

inline void lanczos_strip_group(const uint16_t* s, int64_t sstep, float* c0, float* c1, float* c2) {
    __m256 a[8], b[8], c[8];
    for (int r = 0; r < 8; ++r) lanczos_load_c3x8(s + r * sstep, a[r], b[r], c[r]);
    lanczos_transpose8(a[0], a[1], a[2], a[3], a[4], a[5], a[6], a[7]);
    lanczos_transpose8(b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]);
    lanczos_transpose8(c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]);
    for (int j = 0; j < 8; ++j) {
        _mm256_store_ps(c0 + j * 8, a[j]);
        _mm256_store_ps(c1 + j * 8, b[j]);
        _mm256_store_ps(c2 + j * 8, c[j]);
    }
}

inline __m256 lanczos_strip_row_sums(const float* col, const float* wt) {
    __m256 a = _mm256_add_ps(_mm256_mul_ps(_mm256_load_ps(col), _mm256_loadu_ps(wt)),
                             _mm256_mul_ps(_mm256_load_ps(col + 8), _mm256_loadu_ps(wt + 8)));
    for (int c = 2; c < 8; ++c) {
        a = _mm256_add_ps(a, _mm256_mul_ps(_mm256_load_ps(col + c * 8), _mm256_loadu_ps(wt + c * 8)));
    }
    return a;
}

}

void lanczos4_block_positions_avx2(const double* m, int64_t x, int64_t y, int bw, int16_t* xy,
                                   uint16_t* phase) {
    const double x0 = m[0] * x + m[1] * y + m[2];
    const double y0 = m[3] * x + m[4] * y + m[5];
    const double w0 = m[6] * x + m[7] * y + m[8];
    const __m256d vx0 = _mm256_set1_pd(x0), vy0 = _mm256_set1_pd(y0), vw0 = _mm256_set1_pd(w0);
    const __m256d m0 = _mm256_set1_pd(m[0]), m3 = _mm256_set1_pd(m[3]), m6 = _mm256_set1_pd(m[6]);
    const __m256d tab = _mm256_set1_pd(32.0), zero = _mm256_setzero_pd();
    const __m256d lo = _mm256_set1_pd(static_cast<double>(INT_MIN)), hi = _mm256_set1_pd(static_cast<double>(INT_MAX));
    const __m128i low5 = _mm_set1_epi32(31);
    int x1 = 0;
    for (; x1 + 4 <= bw; x1 += 4) {
        const __m256d c = _mm256_cvtepi32_pd(_mm_setr_epi32(x1, x1 + 1, x1 + 2, x1 + 3));
        __m256d w = _mm256_add_pd(vw0, _mm256_mul_pd(m6, c));
        const __m256d nonzero = _mm256_cmp_pd(w, zero, _CMP_NEQ_UQ);
        w = _mm256_and_pd(_mm256_div_pd(tab, w), nonzero);
        __m256d fx = _mm256_mul_pd(_mm256_add_pd(vx0, _mm256_mul_pd(m0, c)), w);
        __m256d fy = _mm256_mul_pd(_mm256_add_pd(vy0, _mm256_mul_pd(m3, c)), w);
        fx = _mm256_max_pd(lo, _mm256_min_pd(hi, fx));
        fy = _mm256_max_pd(lo, _mm256_min_pd(hi, fy));
        const __m128i ix = _mm256_cvtpd_epi32(_mm256_round_pd(fx, _MM_FROUND_CUR_DIRECTION));
        const __m128i iy = _mm256_cvtpd_epi32(_mm256_round_pd(fy, _MM_FROUND_CUR_DIRECTION));
        const __m128i sx = _mm_srai_epi32(ix, 5), sy = _mm_srai_epi32(iy, 5);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(xy + 2 * x1),
                         _mm_packs_epi32(_mm_unpacklo_epi32(sx, sy), _mm_unpackhi_epi32(sx, sy)));
        const __m128i ph = _mm_add_epi32(_mm_slli_epi32(_mm_and_si128(iy, low5), 5), _mm_and_si128(ix, low5));
        _mm_storel_epi64(reinterpret_cast<__m128i*>(phase + x1), _mm_packus_epi32(ph, ph));
    }
    for (; x1 < bw; ++x1) {
        double w = w0 + m[6] * x1;
        w = w ? 32.0 / w : 0;
        const double fx = std::max(static_cast<double>(INT_MIN), std::min(static_cast<double>(INT_MAX), (x0 + m[0] * x1) * w));
        const double fy = std::max(static_cast<double>(INT_MIN), std::min(static_cast<double>(INT_MAX), (y0 + m[3] * x1) * w));
        const int ix = static_cast<int>(std::nearbyint(fx)), iy = static_cast<int>(std::nearbyint(fy));
        xy[2 * x1] = static_cast<int16_t>(std::min(std::max(ix >> 5, -32768), 32767));
        xy[2 * x1 + 1] = static_cast<int16_t>(std::min(std::max(iy >> 5, -32768), 32767));
        phase[x1] = static_cast<uint16_t>((iy & 31) * 32 + (ix & 31));
    }
}

template <bool HasGain, bool NormalizeGain>
bool lanczos4_strips_c3_u16_impl(const uint16_t* src, int64_t sstep, const int16_t* xy,
                                 const uint16_t* phase, const float* wtab_t, const int* idx, int n,
                                 uint16_t* out, const float* gain, bool swap_rb) {
    float g0 = 0.0f, g1 = 0.0f, g2 = 0.0f;
    if constexpr (HasGain) {
        g0 = swap_rb ? gain[2] : gain[0];
        g1 = gain[1];
        g2 = swap_rb ? gain[0] : gain[2];
    }
    int band_sy[kStripBands], band_lo[kStripBands], band_hi[kStripBands], bands = 0;
    alignas(32) int8_t pixel_band[1024];
    for (int i = 0; i < n; ++i) {
        const int x1 = idx[i];
        const int sy = xy[2 * x1 + 1] - 3, sx = xy[2 * x1] - 3;
        int b = 0;
        while (b < bands && band_sy[b] != sy) ++b;
        if (b == bands) {
            if (bands == kStripBands) return false;
            band_sy[b] = sy; band_lo[b] = sx; band_hi[b] = sx + 8;
            ++bands;
        } else {
            band_lo[b] = std::min(band_lo[b], sx);
            band_hi[b] = std::max(band_hi[b], sx + 8);
        }
        pixel_band[i] = static_cast<int8_t>(b);
    }
    for (int b = 0; b < bands; ++b) {
        if (band_hi[b] - band_lo[b] > kStripColumns) return false;
    }
    float* strip = thread_scratch<LanczosStripScratch>().aligned();
    auto strip_plane = [strip](int b, int ch) -> float* {
        return strip + static_cast<size_t>(b * 3 + ch) * kStripPlaneFloats;
    };
    for (int b = 0; b < bands; ++b) {
        const int lo = band_lo[b], width = band_hi[b] - band_lo[b];
        const uint16_t* row0 = src + static_cast<int64_t>(band_sy[b]) * sstep;
        for (int g = 0; g < width; g += 8) {
            const int c = std::min(g, width - 8);
            lanczos_strip_group(row0 + static_cast<int64_t>(lo + c) * 3, sstep,
                                strip_plane(b, 0) + c * 8, strip_plane(b, 1) + c * 8,
                                strip_plane(b, 2) + c * 8);
        }
    }
    for (int i0 = 0; i0 < n; i0 += 8) {
        const int m = std::min(8, n - i0);
        __m256 q0[8], q1[8], q2[8];
        for (int j = 0; j < 8; ++j) {
            if (j >= m) {
                q0[j] = q1[j] = q2[j] = _mm256_setzero_ps();
                continue;
            }
            const int i = i0 + j, x1 = idx[i], b = pixel_band[i];
            const int off = (xy[2 * x1] - 3 - band_lo[b]) * 8;
            const float* wt = wtab_t + static_cast<size_t>(phase[x1]) * 64;
            q0[j] = lanczos_strip_row_sums(strip_plane(b, 0) + off, wt);
            q1[j] = lanczos_strip_row_sums(strip_plane(b, 1) + off, wt);
            q2[j] = lanczos_strip_row_sums(strip_plane(b, 2) + off, wt);
        }
        alignas(32) int32_t v0[8], v1[8], v2[8];
        _mm256_store_si256(reinterpret_cast<__m256i*>(v0), lanczos_finish8<HasGain, NormalizeGain>(q0, g0));
        _mm256_store_si256(reinterpret_cast<__m256i*>(v1), lanczos_finish8<HasGain, NormalizeGain>(q1, g1));
        _mm256_store_si256(reinterpret_cast<__m256i*>(v2), lanczos_finish8<HasGain, NormalizeGain>(q2, g2));
        for (int j = 0; j < m; ++j) {
            uint16_t* d = out + static_cast<int64_t>(idx[i0 + j]) * 3;
            d[0] = static_cast<uint16_t>(swap_rb ? v2[j] : v0[j]);
            d[1] = static_cast<uint16_t>(v1[j]);
            d[2] = static_cast<uint16_t>(swap_rb ? v0[j] : v2[j]);
        }
    }
    return true;
}

bool lanczos4_strips_c3_u16_avx2(const uint16_t* src, int64_t sstep, const int16_t* xy,
                                 const uint16_t* phase, const float* wtab_t, const int* idx, int n,
                                 uint16_t* out, const float* gain, bool normalize_gain, bool swap_rb) {
    if (gain) {
        if (normalize_gain) {
            return lanczos4_strips_c3_u16_impl<true, true>(src, sstep, xy, phase, wtab_t, idx, n, out, gain, swap_rb);
        }
        return lanczos4_strips_c3_u16_impl<true, false>(src, sstep, xy, phase, wtab_t, idx, n, out, gain, swap_rb);
    }
    return lanczos4_strips_c3_u16_impl<false, false>(src, sstep, xy, phase, wtab_t, idx, n, out, nullptr, swap_rb);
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
void depth_axis_iir_y_unguided_avx2(const uint16_t*, int64_t, uint16_t*, int64_t, int64_t, int64_t, int64_t, int64_t, uint32_t, uint32_t) {}
void depth_axis_iir_y_guided_avx2(const uint16_t*, int64_t, const uint16_t*, int64_t, uint16_t*, int64_t, int64_t, int64_t, int64_t, int64_t, uint32_t, uint32_t) {}
void depth_axis_iir_x_unguided_avx2(const uint16_t*, int64_t, uint16_t*, int64_t, int64_t, int64_t, int64_t, int64_t, uint32_t, uint32_t) {}
void depth_axis_iir_x_guided_avx2(const uint16_t*, int64_t, const uint16_t*, int64_t, uint16_t*, int64_t, int64_t, int64_t, int64_t, int64_t, uint32_t, uint32_t) {}
void burt_laplacian_row_i32_avx2(const int32_t*, const int32_t*, const int32_t*, int32_t*, int64_t, int64_t, int32_t, int32_t) {}
void select_a_blend_pair_i32_avx2(const int32_t*, const int32_t*, uint32_t*, int64_t, uint32_t, uint32_t) {}
int select_a_with_bg_packed_row_avx2(int32_t*, const int32_t*, int64_t, const void*, bool, void*, bool, int64_t, int64_t, int64_t, int64_t, float*, uint32_t*, int64_t, bool, int state) { return state; }
void pyr_down_horiz_raw_3c_row_avx2(const void*, bool, float*, int64_t, float, float, float) {}
void select_a_combine_m2_to_m5_avx2(const uint32_t*, const uint32_t*, uint32_t*, uint32_t, uint32_t, const uint32_t*, const uint32_t*, uint32_t*, uint32_t, uint32_t, const uint32_t*, const uint32_t*, uint32_t*, uint32_t, uint32_t, const uint32_t*, const uint32_t*, uint32_t*, uint32_t, uint32_t, int64_t) {}
void select_a_response_pairs_avx2(const void*, bool, const uint32_t*, const uint32_t*, const uint32_t*, const uint32_t*, const uint32_t*, const uint32_t*, int32_t*, int64_t) {}
void quantize_f32_to_u16_row_avx2(const float*, uint16_t*, int64_t, float) {}
void quantize_f32_to_u8_row_avx2(const float*, uint8_t*, int64_t) {}
uint64_t sum_u8_row_avx2(const uint8_t*, int64_t) { return 0; }
uint64_t sum_u16_row_avx2(const uint16_t*, int64_t) { return 0; }
bool sum_u16_normalized_row_avx2(const uint16_t*, int64_t, double*) { return false; }
void sum_u16_normalized_rgb_row_avx2(const uint16_t*, int64_t, double*) {}
void exposure_gain_u16_row_avx2(const uint16_t*, uint16_t*, int64_t, float, float) {}
void exposure_gain_u8_row_avx2(const uint8_t*, uint8_t*, int64_t, float, float) {}
void exposure_gain_f32_row_avx2(const float*, float*, int64_t, float, float) {}
void down2_row_u16_to_i32_avx2(const uint16_t*, const uint16_t*, int32_t*, int64_t, int32_t) {}
void gray_rgb_u8_row_avx2(const uint8_t*, uint16_t*, int32_t*, int64_t, int32_t, bool, bool) {}
void gray_rgb_u16_row_avx2(const uint16_t*, uint16_t*, int32_t*, int64_t, int32_t, bool, bool) {}
void merge_recip_packed_row_avx2(const uint16_t*, const void*, bool, void*, bool, int64_t, int64_t, int64_t, int64_t, int64_t, int32_t, int32_t, uint64_t, int32_t) {}
int select_a_no_bg_packed_row_avx2(int32_t*, const int32_t*, int64_t, const void*, bool, void*, bool, int64_t, int64_t, int64_t, int64_t, int64_t, int state, int64_t, int, int) { return state; }
void tile_accumulate_f32_1c_row_avx2(const float*, const float*, float*, float*, int64_t) {}
void tile_finalize_3c_row_avx2(const float*, const float*, uint8_t*, float*, int64_t, int64_t, bool) {}
bool pyr_any_gt_u16_avx2(const uint16_t*, const uint16_t*, int64_t) { return false; }
void pyr_level0_merge_3c_row_avx2(const uint16_t*, uint16_t*, uint16_t*, const float*, const float*, const float*, const float*, const float*, const void*, bool, float*, int64_t, float, uint16_t, bool, float, float, float, float, float, float) {}
void pyr_level0_merge_3c_span_avx2(const uint16_t*, uint16_t*, uint16_t*, const float*, const float*, const float*, const float*, const float*, const void*, bool, float*, int64_t, int64_t, float, uint16_t, bool, float, float, float, float, float, float) {}
void pyr_merge_f32_3c_row_avx2(const uint16_t*, uint16_t*, uint16_t*, const float*, float*, int64_t, uint16_t) {}
void pyr_output_f32_to_u8_row_avx2(const float*, uint8_t*, int64_t) {}
void pyr_output_f32_to_f32_row_avx2(const float*, float*, int64_t) {}
void pyr_up_horiz_1c_row_avx2(const float*, float*, int64_t, int64_t, float, float, float, float) {}
void pyr_up_horiz_3c_row_avx2(const float*, float*, int64_t, int64_t, float, float, float, float) {}
void pyr_down_horiz_f32_3c_row_avx2(const float*, float*, int64_t, float, float) {}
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
void resample_u16_vert_acc_row_avx2_fma(const uint16_t*, float*, int64_t, float) {}
void resample_u16_horiz_rep_row_avx2_fma(const float*, float*, uint16_t*, int64_t, int64_t, const int32_t*, const float*, int64_t, int64_t, int64_t) {}
void resample_u16_horiz_2tap_row_avx2_fma(const float*, uint16_t*, int64_t, const int32_t*, int64_t, const float*, int64_t) {}
void guide_row_u16_avx2(uint16_t*, const float*, int64_t) {}
void activity_row_u16_avx2(const uint16_t*, const uint16_t*, uint16_t*, int64_t) {}
void detail_row_u16_avx2(const uint16_t*, const uint16_t*, uint16_t*, int64_t) {}
void select_activity_row_u16_avx2(const uint16_t*, uint16_t*, uint16_t*, uint16_t*, int64_t, uint16_t, uint32_t) {}
void select_detail_row_u16_avx2(const uint16_t*, uint16_t*, uint16_t*, uint16_t*, int64_t, uint16_t) {}
void output_u16_to_u8_row_avx2(const uint16_t*, uint8_t*, int64_t, bool) {}
void output_u16_to_f32_row_avx2(const uint16_t*, float*, int64_t, float) {}
void tile_accumulate_3c_row_avx2(const void*, int, const float*, float*, float*, int64_t) {}
void ecc_prepare_level_row_avx2(const float*, const float*, const float*, int, int, double, double, double, double, double, int, bool, bool, float*, float*, float*, double&, double*, double*, double*) {}
void ecc_ic_pass_all_in_row_p6_avx2(const float*, int, int, const float*, const float*, const float*, int, double, double, double, double, double, double, double, double&, double&, double&, double*) {}
void ecc_ic_pass_all_in_row_p8_avx2(const float*, int, int, const float*, const float*, const float*, int, double, double, double, double, double, double, double, double, double, double&, double&, double&, double*) {}
void lanczos4_interior_c3_u16_avx2(const uint16_t*, int64_t, const int16_t*, const uint16_t*, const float*, const int*, int, uint16_t*, const float*, bool, bool) {}
void lanczos4_interior_c3_u8_avx2(const uint8_t*, int64_t, const int16_t*, const uint16_t*, const int16_t*, const int*, int, uint8_t*, const float*, bool) {}
void lanczos4_block_positions_avx2(const double*, int64_t, int64_t, int, int16_t*, uint16_t*) {}
bool lanczos4_strips_c3_u16_avx2(const uint16_t*, int64_t, const int16_t*, const uint16_t*, const float*, const int*, int, uint16_t*, const float*, bool, bool) { return false; }

#endif

}
}
