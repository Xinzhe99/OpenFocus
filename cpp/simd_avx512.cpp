#include "simd_dispatch.hpp"

#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>

#if defined(__x86_64__) || defined(_M_X64)
#define OPENFOCUS_AVX512_X86 1
#include <immintrin.h>
#if defined(_MSC_VER)
#include <intrin.h>
#else
#include <cpuid.h>
#endif
#else
#define OPENFOCUS_AVX512_X86 0
#endif

// The 512-bit kernels are only emitted when the compiler was told the target has
// AVX-512F/BW/VL (CMake adds those flags to this file alone on x86-64). On any
// other build the entry points forward to the AVX2 ones and use_avx512() is false.
#if OPENFOCUS_AVX512_X86 && defined(__AVX512F__) && defined(__AVX512BW__) && defined(__AVX512VL__)
#define OPENFOCUS_AVX512_COMPILED 1
#else
#define OPENFOCUS_AVX512_COMPILED 0
#endif

namespace openfocus {
namespace simd {
namespace {

// CPUID plus the OS AVX-512 state check: XCR0 must enable opmask, ZMM_Hi256 and
// Hi16_ZMM (bits 5-7) on top of the SSE/AVX state, exactly as for AVX2.
bool cpu_supports_avx512() {
#if OPENFOCUS_AVX512_COMPILED
    unsigned int eax = 0, ebx = 0, ecx = 0, edx = 0;
#if defined(_MSC_VER)
    int info1[4] = {0, 0, 0, 0};
    __cpuid(info1, 0);
    if (info1[0] < 7) {
        return false;
    }
    __cpuidex(info1, 1, 0);
    eax = static_cast<unsigned int>(info1[0]);
    ebx = static_cast<unsigned int>(info1[1]);
    ecx = static_cast<unsigned int>(info1[2]);
    edx = static_cast<unsigned int>(info1[3]);
#else
    if (!__get_cpuid(0, &eax, &ebx, &ecx, &edx) || eax < 7) {
        return false;
    }
    __cpuid_count(1, 0, eax, ebx, ecx, edx);
#endif
    const bool osxsave = (ecx & (1u << 27)) != 0;
    const bool avx = (ecx & (1u << 28)) != 0;
    if (!osxsave || !avx) {
        return false;
    }
    uint64_t xcr0 = 0;
#if defined(_MSC_VER)
    xcr0 = _xgetbv(0);
#else
    uint32_t xlo = 0, xhi = 0;
    __asm__ volatile("xgetbv" : "=a"(xlo), "=d"(xhi) : "c"(0));
    xcr0 = (static_cast<uint64_t>(xhi) << 32) | xlo;
#endif
    if ((xcr0 & 0xE6ull) != 0xE6ull) {
        return false;
    }
#if defined(_MSC_VER)
    int info7[4] = {0, 0, 0, 0};
    __cpuidex(info7, 7, 0);
    const uint32_t ebx7 = static_cast<uint32_t>(info7[1]);
#else
    __cpuid_count(7, 0, eax, ebx, ecx, edx);
    const uint32_t ebx7 = ebx;
#endif
    return (ebx7 & (1u << 16)) != 0    // AVX512F
        && (ebx7 & (1u << 30)) != 0    // AVX512BW
        && (ebx7 & (1u << 31)) != 0;   // AVX512VL
#else
    return false;
#endif
}

}  // namespace

bool use_avx512() {
    static const bool kCpuSupports = cpu_supports_avx512();
    if (!kCpuSupports) {
        return false;
    }
    // Diagnostic override next to set_force_scalar(): pinning the backend to
    // avx2 (or scalar) makes the AVX2 entry points run again. The scalar code is
    // still selected by set_force_scalar(true).
    const char* backend = std::getenv("OPENFOCUS_SIMD_BACKEND");
    if (backend != nullptr
        && (std::strcmp(backend, "avx2") == 0 || std::strcmp(backend, "scalar") == 0)) {
        return false;
    }
    return true;
}

#if OPENFOCUS_AVX512_COMPILED

void pyr_down_vertical_row_f32_avx512(
    const float* p0, const float* p1, const float* p2, const float* p3,
    float* dst, int64_t elems, float d0, float d1
) {
    const __m512 vd0 = _mm512_set1_ps(d0);
    const __m512 vd1 = _mm512_set1_ps(d1);
    int64_t i = 0;
    // Two independent blocks per iteration hide the add-chain latency.
    for (; i + 32 <= elems; i += 32) {
        __m512 a = _mm512_mul_ps(_mm512_loadu_ps(p0 + i), vd0);
        __m512 b = _mm512_mul_ps(_mm512_loadu_ps(p0 + i + 16), vd0);
        a = _mm512_add_ps(a, _mm512_mul_ps(_mm512_loadu_ps(p1 + i), vd1));
        b = _mm512_add_ps(b, _mm512_mul_ps(_mm512_loadu_ps(p1 + i + 16), vd1));
        a = _mm512_add_ps(a, _mm512_mul_ps(_mm512_loadu_ps(p2 + i), vd1));
        b = _mm512_add_ps(b, _mm512_mul_ps(_mm512_loadu_ps(p2 + i + 16), vd1));
        a = _mm512_add_ps(a, _mm512_mul_ps(_mm512_loadu_ps(p3 + i), vd0));
        b = _mm512_add_ps(b, _mm512_mul_ps(_mm512_loadu_ps(p3 + i + 16), vd0));
        _mm512_storeu_ps(dst + i, a);
        _mm512_storeu_ps(dst + i + 16, b);
    }
    for (; i + 16 <= elems; i += 16) {
        __m512 v = _mm512_mul_ps(_mm512_loadu_ps(p0 + i), vd0);
        v = _mm512_add_ps(v, _mm512_mul_ps(_mm512_loadu_ps(p1 + i), vd1));
        v = _mm512_add_ps(v, _mm512_mul_ps(_mm512_loadu_ps(p2 + i), vd1));
        v = _mm512_add_ps(v, _mm512_mul_ps(_mm512_loadu_ps(p3 + i), vd0));
        _mm512_storeu_ps(dst + i, v);
    }
    for (; i < elems; ++i) {
        float v = p0[i] * d0;
        v += p1[i] * d1;
        v += p2[i] * d1;
        dst[i] = v + p3[i] * d0;
    }
}

void pyr_down_horiz_f32_3c_row_avx512(
    const float* sr, float* h_row, int64_t ix_stop, float d0, float d1
) {
    const __m512 vd0 = _mm512_set1_ps(d0);
    const __m512 vd1 = _mm512_set1_ps(d1);
    // Lane l holds the result for pixel x + l / 6, channel l % 3, for l = 6k,
    // 6k + 1, 6k + 2; the remaining lanes are compacted away before the store.
    const __m512i kCompact = _mm512_setr_epi32(0, 1, 2, 6, 7, 8, 12, 13, 14, 0, 0, 0, 0, 0, 0, 0);
    int64_t x = 1;
    for (; x + 3 < ix_stop; x += 3) {
        const float* p = sr + (2 * x - 1) * 3;
        const __m512 w0 = _mm512_loadu_ps(p);
        const __m512 w1 = _mm512_loadu_ps(p + 3);
        const __m512 w2 = _mm512_loadu_ps(p + 6);
        const __m512 w3 = _mm512_loadu_ps(p + 9);
        __m512 v = _mm512_mul_ps(w0, vd0);
        v = _mm512_add_ps(v, _mm512_mul_ps(w1, vd1));
        v = _mm512_add_ps(v, _mm512_mul_ps(w2, vd1));
        v = _mm512_add_ps(v, _mm512_mul_ps(w3, vd0));
        _mm512_mask_storeu_ps(h_row + x * 3, 0x0FFF, _mm512_permutexvar_ps(kCompact, v));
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

void pyr_up_horiz_1c_row_avx512(
    const float* sr, float* dr, int64_t ix_start, int64_t pair_stop,
    float e0, float e1, float e2, float e3
) {
    const __m512 ve0 = _mm512_set1_ps(e0);
    const __m512 ve1 = _mm512_set1_ps(e1);
    const __m512 ve2 = _mm512_set1_ps(e2);
    const __m512 ve3 = _mm512_set1_ps(e3);
    const __m512i kLo = _mm512_setr_epi32(0, 16, 1, 17, 2, 18, 3, 19, 4, 20, 5, 21, 6, 22, 7, 23);
    const __m512i kHi = _mm512_setr_epi32(8, 24, 9, 25, 10, 26, 11, 27, 12, 28, 13, 29, 14, 30, 15, 31);
    int64_t x = ix_start;
    for (; x + 32 <= pair_stop; x += 32) {
        const float* p = sr + x / 2 - 2;
        const __m512 s0 = _mm512_loadu_ps(p);
        const __m512 s1 = _mm512_loadu_ps(p + 1);
        const __m512 s2 = _mm512_loadu_ps(p + 2);
        const __m512 s3 = _mm512_loadu_ps(p + 3);
        const __m512 s4 = _mm512_loadu_ps(p + 4);
        __m512 ve = _mm512_add_ps(
            _mm512_add_ps(_mm512_add_ps(_mm512_mul_ps(s0, ve0), _mm512_mul_ps(s1, ve1)),
                          _mm512_mul_ps(s2, ve2)),
            _mm512_mul_ps(s3, ve3));
        __m512 vo = _mm512_add_ps(
            _mm512_add_ps(_mm512_add_ps(_mm512_mul_ps(s1, ve3), _mm512_mul_ps(s2, ve2)),
                          _mm512_mul_ps(s3, ve1)),
            _mm512_mul_ps(s4, ve0));
        _mm512_storeu_ps(dr + x, _mm512_permutex2var_ps(ve, kLo, vo));
        _mm512_storeu_ps(dr + x + 16, _mm512_permutex2var_ps(ve, kHi, vo));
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

void pyr_up_horiz_3c_row_avx512(
    const float* sr, float* dr, int64_t ix_start, int64_t pair_stop,
    float e0, float e1, float e2, float e3
) {
    const __m512 ve0 = _mm512_set1_ps(e0);
    const __m512 ve1 = _mm512_set1_ps(e1);
    const __m512 ve2 = _mm512_set1_ps(e2);
    const __m512 ve3 = _mm512_set1_ps(e3);
    // even lanes 0-2/3-5 are pixels x/x+2, odd lanes 0-2/3-5 are x+1/x+3.
    const __m512i kInterleave = _mm512_setr_epi32(
        0, 1, 2, 16, 17, 18, 3, 4, 5, 19, 20, 21, 6, 7, 8, 22);
    const __m512 vzero = _mm512_setzero_ps();
    int64_t x = ix_start;
    for (; x + 4 <= pair_stop; x += 4) {
        const float* p = sr + (x / 2 - 2) * 3;
        const __m512 w0 = _mm512_maskz_loadu_ps(0x003F, p);
        const __m512 w1 = _mm512_maskz_loadu_ps(0x003F, p + 3);
        const __m512 w2 = _mm512_maskz_loadu_ps(0x003F, p + 6);
        const __m512 w3 = _mm512_maskz_loadu_ps(0x003F, p + 9);
        const __m512 w4 = _mm512_maskz_loadu_ps(0x003F, p + 12);
        __m512 even = _mm512_mul_ps(w0, ve0);
        even = _mm512_add_ps(even, _mm512_mul_ps(w1, ve1));
        even = _mm512_add_ps(even, _mm512_mul_ps(w2, ve2));
        even = _mm512_add_ps(_mm512_add_ps(even, _mm512_mul_ps(w3, ve3)), vzero);
        __m512 odd = _mm512_add_ps(vzero, _mm512_mul_ps(w1, ve3));
        odd = _mm512_add_ps(odd, _mm512_mul_ps(w2, ve2));
        odd = _mm512_add_ps(odd, _mm512_mul_ps(w3, ve1));
        odd = _mm512_add_ps(odd, _mm512_mul_ps(w4, ve0));
        _mm512_mask_storeu_ps(
            dr + x * 3, 0x0FFF, _mm512_permutex2var_ps(even, kInterleave, odd));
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

void pyr_output_f32_to_u8_row_avx512(const float* sr, uint8_t* dr, int64_t elems) {
    const __m512 v_zero = _mm512_setzero_ps();
    const __m512 v_one = _mm512_set1_ps(1.0f);
    const __m512 v_65535 = _mm512_set1_ps(65535.0f);
    int64_t i = 0;
    for (; i + 16 <= elems; i += 16) {
        __m512 v = _mm512_loadu_ps(sr + i);
        v = _mm512_mask_blend_ps(_mm512_cmp_ps_mask(v, v_zero, _CMP_LT_OQ), v, v_zero);
        v = _mm512_mask_blend_ps(_mm512_cmp_ps_mask(v, v_one, _CMP_GT_OQ), v, v_one);
        const __m512i q = _mm512_srli_epi32(_mm512_cvttps_epi32(_mm512_mul_ps(v, v_65535)), 8);
        const __m128i p8 = _mm512_cvtusepi32_epi8(q);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dr + i), p8);
    }
    for (; i < elems; ++i) {
        const float v = sr[i] < 0.0f ? 0.0f : (sr[i] > 1.0f ? 1.0f : sr[i]);
        dr[i] = static_cast<uint8_t>(static_cast<int32_t>(v * 65535.0f) >> 8);
    }
}

void pyr_output_f32_to_f32_row_avx512(const float* sr, float* dr, int64_t elems) {
    constexpr float kInv257 = static_cast<float>(1.0 / 257.0);
    const __m512 v_zero = _mm512_setzero_ps();
    const __m512 v_one = _mm512_set1_ps(1.0f);
    const __m512 v_65535 = _mm512_set1_ps(65535.0f);
    const __m512 v_inv257 = _mm512_set1_ps(kInv257);
    int64_t i = 0;
    for (; i + 16 <= elems; i += 16) {
        __m512 v = _mm512_loadu_ps(sr + i);
        v = _mm512_mask_blend_ps(_mm512_cmp_ps_mask(v, v_zero, _CMP_LT_OQ), v, v_zero);
        v = _mm512_mask_blend_ps(_mm512_cmp_ps_mask(v, v_one, _CMP_GT_OQ), v, v_one);
        const __m512 rounded = _mm512_roundscale_ps(
            _mm512_mul_ps(v, v_65535), _MM_FROUND_CUR_DIRECTION | _MM_FROUND_NO_EXC);
        _mm512_storeu_ps(dr + i, _mm512_mul_ps(rounded, v_inv257));
    }
    for (; i < elems; ++i) {
        const float v = sr[i] < 0.0f ? 0.0f : (sr[i] > 1.0f ? 1.0f : sr[i]);
        dr[i] = std::nearbyintf(v * 65535.0f) * kInv257;
    }
}

#else

void pyr_down_vertical_row_f32_avx512(
    const float* p0, const float* p1, const float* p2, const float* p3,
    float* dst, int64_t elems, float d0, float d1
) {
    pyr_down_vertical_row_f32_avx2(p0, p1, p2, p3, dst, elems, d0, d1);
}

void pyr_down_horiz_f32_3c_row_avx512(
    const float* sr, float* h_row, int64_t ix_stop, float d0, float d1
) {
    pyr_down_horiz_f32_3c_row_avx2(sr, h_row, ix_stop, d0, d1);
}

void pyr_up_horiz_1c_row_avx512(
    const float* sr, float* dr, int64_t ix_start, int64_t pair_stop,
    float e0, float e1, float e2, float e3
) {
    pyr_up_horiz_1c_row_avx2(sr, dr, ix_start, pair_stop, e0, e1, e2, e3);
}

void pyr_up_horiz_3c_row_avx512(
    const float* sr, float* dr, int64_t ix_start, int64_t pair_stop,
    float e0, float e1, float e2, float e3
) {
    pyr_up_horiz_3c_row_avx2(sr, dr, ix_start, pair_stop, e0, e1, e2, e3);
}

void pyr_output_f32_to_u8_row_avx512(const float* sr, uint8_t* dr, int64_t elems) {
    pyr_output_f32_to_u8_row_avx2(sr, dr, elems);
}

void pyr_output_f32_to_f32_row_avx512(const float* sr, float* dr, int64_t elems) {
    pyr_output_f32_to_f32_row_avx2(sr, dr, elems);
}

#endif

}  // namespace simd
}  // namespace openfocus
