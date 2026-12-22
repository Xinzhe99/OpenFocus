#include "simd_avx2_common.hpp"
#include "simd_dispatch.hpp"
#include "thread_scratch.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

namespace openfocus {
namespace simd {

#if OPENFOCUS_X86_64

namespace {

struct DepthSimdScratch {
    std::vector<uint16_t> first_u16, source, guide, output;
    std::vector<uint32_t> first_u32, acc;
};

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

}  // namespace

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

#else

void depth_axis_iir_y_unguided_avx2(const uint16_t*, int64_t, uint16_t*, int64_t, int64_t, int64_t, int64_t, int64_t, uint32_t, uint32_t) {}
void depth_axis_iir_y_guided_avx2(const uint16_t*, int64_t, const uint16_t*, int64_t, uint16_t*, int64_t, int64_t, int64_t, int64_t, int64_t, uint32_t, uint32_t) {}
void depth_axis_iir_x_unguided_avx2(const uint16_t*, int64_t, uint16_t*, int64_t, int64_t, int64_t, int64_t, int64_t, uint32_t, uint32_t) {}
void depth_axis_iir_x_guided_avx2(const uint16_t*, int64_t, const uint16_t*, int64_t, uint16_t*, int64_t, int64_t, int64_t, int64_t, int64_t, uint32_t, uint32_t) {}
void quantize_f32_to_u16_row_avx2(const float*, uint16_t*, int64_t, float) {}
void quantize_f32_to_u8_row_avx2(const float*, uint8_t*, int64_t) {}
uint64_t sum_u8_row_avx2(const uint8_t*, int64_t) { return 0; }
uint64_t sum_u16_row_avx2(const uint16_t*, int64_t) { return 0; }
bool sum_u16_normalized_row_avx2(const uint16_t*, int64_t, double*) { return false; }
void sum_u16_normalized_rgb_row_avx2(const uint16_t*, int64_t, double*) {}
void exposure_gain_u16_row_avx2(const uint16_t*, uint16_t*, int64_t, float, float) {}
void exposure_gain_u8_row_avx2(const uint8_t*, uint8_t*, int64_t, float, float) {}
void exposure_gain_f32_row_avx2(const float*, float*, int64_t, float, float) {}
void tile_accumulate_f32_1c_row_avx2(const float*, const float*, float*, float*, int64_t) {}
void tile_finalize_3c_row_avx2(const float*, const float*, uint8_t*, float*, int64_t, int64_t, bool) {}
void tile_accumulate_3c_row_avx2(const void*, int, const float*, float*, float*, int64_t) {}

#endif

}  // namespace simd
}  // namespace openfocus
