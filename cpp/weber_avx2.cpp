#include "weber_avx2.hpp"

#if defined(__AVX2__)

#include <immintrin.h>

#include <type_traits>

// AVX2 row kernels for OpenFocus A Weber finalization. Compiled with -mavx2
// and floating-point contraction disabled (-ffp-contract=off / /fp:strict), so
// every product, sum, division, and rounding operation matches the scalar
// reference bit for bit.

namespace openfocus::weber {
namespace {

constexpr float kWeightFloor = static_cast<float>(1e-12);

inline void store8_u8_rounded_clamped(uint8_t* dst, __m256 val, __m256 v_zero, __m256 v_255) {
    const __m256 rounded = _mm256_round_ps(val, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    const __m256 clamped = _mm256_min_ps(_mm256_max_ps(rounded, v_zero), v_255);
    const __m256i qi = _mm256_cvttps_epi32(clamped);
    const __m256i p16 = _mm256_permute4x64_epi64(_mm256_packs_epi32(qi, qi), 0xD8);
    const __m128i p8 = _mm_packus_epi16(_mm256_castsi256_si128(p16), _mm256_castsi256_si128(p16));
    _mm_storel_epi64(reinterpret_cast<__m128i*>(dst), p8);
}

inline void store8_u8_domain(uint8_t* dst, __m256 val, __m256 v_zero, __m256 v_65535) {
    const __m256 clamped = _mm256_min_ps(_mm256_max_ps(val, v_zero), v_65535);
    const __m256i qi = _mm256_cvttps_epi32(clamped);
    const __m256i hi = _mm256_srli_epi32(qi, 8);
    const __m256i p16 = _mm256_permute4x64_epi64(_mm256_packs_epi32(hi, hi), 0xD8);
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

int64_t finalize_row_u8_domain_impl(const float* accum, const float* weight_sum,
                                    uint8_t* out, int64_t width, int64_t channels) {
    if (channels != 1 && channels != 3) {
        return 0;
    }
    const __m256 v_floor = _mm256_set1_ps(kWeightFloor);
    const __m256 v_zero = _mm256_setzero_ps();
    const __m256 v_65535 = _mm256_set1_ps(65535.0f);
    int64_t x = 0;

    if (channels == 1) {
        for (; x + 8 <= width; x += 8) {
            const __m256 denom = _mm256_max_ps(_mm256_loadu_ps(weight_sum + x), v_floor);
            const __m256 val = _mm256_div_ps(_mm256_loadu_ps(accum + x), denom);
            store8_u8_domain(out + x, val, v_zero, v_65535);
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
            store8_u8_domain(out + off, val0, v_zero, v_65535);
            store8_u8_domain(out + off + 8, val1, v_zero, v_65535);
            store8_u8_domain(out + off + 16, val2, v_zero, v_65535);
        }
    }
    return x;
}

}  // namespace

int64_t finalize_row_u8_avx2(const float* accum, const float* weight_sum,
                             uint8_t* out, int64_t width, int64_t channels) {
    return finalize_row_impl(accum, weight_sum, out, width, channels);
}

int64_t finalize_row_u8_domain_avx2(const float* accum, const float* weight_sum,
                                    uint8_t* out, int64_t width, int64_t channels) {
    return finalize_row_u8_domain_impl(accum, weight_sum, out, width, channels);
}

int64_t finalize_row_f32_avx2(const float* accum, const float* weight_sum,
                              float* out, int64_t width, int64_t channels) {
    return finalize_row_impl(accum, weight_sum, out, width, channels);
}

}  // namespace openfocus::weber

#else

namespace openfocus::weber {

int64_t finalize_row_u8_avx2(const float*, const float*, uint8_t*, int64_t, int64_t) { return 0; }
int64_t finalize_row_u8_domain_avx2(const float*, const float*, uint8_t*, int64_t, int64_t) { return 0; }
int64_t finalize_row_f32_avx2(const float*, const float*, float*, int64_t, int64_t) { return 0; }

}  // namespace openfocus::weber

#endif
