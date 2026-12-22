#include "simd_avx2_common.hpp"
#include "simd_dispatch.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <type_traits>

#if OPENFOCUS_X86_64
#if defined(_MSC_VER)
#include <intrin.h>
#else
#include <cpuid.h>
#endif
#endif

namespace openfocus {
namespace simd {
namespace {

std::atomic<bool> g_force_scalar{false};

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

}  // namespace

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

namespace {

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

#else

void burt_laplacian_row_i32_avx2(const int32_t*, const int32_t*, const int32_t*, int32_t*, int64_t, int64_t, int32_t, int32_t) {}
void select_a_blend_pair_i32_avx2(const int32_t*, const int32_t*, uint32_t*, int64_t, uint32_t, uint32_t) {}
int select_a_with_bg_packed_row_avx2(int32_t*, const int32_t*, int64_t, const void*, bool, void*, bool, int64_t, int64_t, int64_t, int64_t, float*, uint32_t*, int64_t, bool, int state) { return state; }
void select_a_combine_m2_to_m5_avx2(const uint32_t*, const uint32_t*, uint32_t*, uint32_t, uint32_t, const uint32_t*, const uint32_t*, uint32_t*, uint32_t, uint32_t, const uint32_t*, const uint32_t*, uint32_t*, uint32_t, uint32_t, const uint32_t*, const uint32_t*, uint32_t*, uint32_t, uint32_t, int64_t) {}
void select_a_response_pairs_avx2(const void*, bool, const uint32_t*, const uint32_t*, const uint32_t*, const uint32_t*, const uint32_t*, const uint32_t*, int32_t*, int64_t) {}
void down2_row_u16_to_i32_avx2(const uint16_t*, const uint16_t*, int32_t*, int64_t, int32_t) {}
void gray_rgb_u8_row_avx2(const uint8_t*, uint16_t*, int32_t*, int64_t, int32_t, bool, bool) {}
void gray_rgb_u16_row_avx2(const uint16_t*, uint16_t*, int32_t*, int64_t, int32_t, bool, bool) {}
void merge_recip_packed_row_avx2(const uint16_t*, const void*, bool, void*, bool, int64_t, int64_t, int64_t, int64_t, int64_t, int32_t, int32_t, uint64_t, int32_t) {}
int select_a_no_bg_packed_row_avx2(int32_t*, const int32_t*, int64_t, const void*, bool, void*, bool, int64_t, int64_t, int64_t, int64_t, int64_t, int state, int64_t, int, int) { return state; }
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

#endif

}  // namespace simd
}  // namespace openfocus
