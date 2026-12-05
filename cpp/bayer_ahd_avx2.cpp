#include "bayer_ahd_rows.hpp"

#if defined(__AVX2__)

#include <immintrin.h>

// AVX2 rows of the Bayer AHD demosaic. Built with -mavx2 and no floating-point contraction
// (no FMA), so every product and sum rounds exactly as in the scalar build.

namespace openfocus {
namespace bayer_ahd_rows {
namespace {

inline __m256i load8_u16(const uint16_t* p) {
    return _mm256_cvtepu16_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(p)));
}

inline __m256i load8_i16(const int16_t* p) {
    return _mm256_cvtepi16_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(p)));
}

inline void store8_u16(uint16_t* p, __m256i v) {
    const __m256i packed = _mm256_packus_epi32(v, v);  // values are already 0..65535
    _mm_storeu_si128(reinterpret_cast<__m128i*>(p),
                     _mm256_castsi256_si128(_mm256_permute4x64_epi64(packed, 0x08)));
}

inline void store8_i16(int16_t* p, __m256i v) {
    const __m256i packed = _mm256_packs_epi32(v, v);  // values already fit int16
    _mm_storeu_si128(reinterpret_cast<__m128i*>(p),
                     _mm256_castsi256_si128(_mm256_permute4x64_epi64(packed, 0x08)));
}

inline __m256i clip16(__m256i v) {
    return _mm256_min_epi32(_mm256_max_epi32(v, _mm256_setzero_si256()), _mm256_set1_epi32(65535));
}

// a <= b as unsigned 32-bit lanes.
inline __m256i less_equal_u32(__m256i a, __m256i b) {
    return _mm256_cmpeq_epi32(_mm256_max_epu32(a, b), b);
}

}  // namespace

int color_row_avx2(const ColorRow& row, int x, int x_end) {
    const __m256i lane = _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7);
    // Lanes at green sites; the pattern repeats every two columns, so it is fixed per row.
    const __m256i green = _mm256_cmpeq_epi32(
        _mm256_and_si256(_mm256_add_epi32(lane, _mm256_set1_epi32(x)), _mm256_set1_epi32(1)),
        _mm256_set1_epi32(row.green_parity & 1));
    const __m256i one = _mm256_set1_epi32(1);
    __m256 m[3][3];
    for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 3; ++j) {
            m[i][j] = _mm256_set1_ps(row.xyz_cam[i][j]);
        }
    }
    const __m256 half = _mm256_set1_ps(0.5f);
    const __m256 k116 = _mm256_set1_ps(116.0f);
    const __m256 k16 = _mm256_set1_ps(16.0f);
    const __m256 k64 = _mm256_set1_ps(64.0f);
    const __m256 k32000 = _mm256_set1_ps(32000.0f);
    const __m256 k12800 = _mm256_set1_ps(12800.0f);
    for (; x + 8 <= x_end; x += 8) {
        const __m256i c1 = load8_u16(row.centre + x);
        const __m256i g1 = load8_u16(row.green_centre + x);
        // Green sites: the row colour from left/right, the other from above/below.
        const __m256i along = clip16(_mm256_add_epi32(c1, _mm256_srai_epi32(
            _mm256_sub_epi32(_mm256_add_epi32(load8_u16(row.centre + x - 1), load8_u16(row.centre + x + 1)),
                             _mm256_add_epi32(load8_u16(row.green_centre + x - 1),
                                              load8_u16(row.green_centre + x + 1))), 1)));
        const __m256i across = clip16(_mm256_add_epi32(c1, _mm256_srai_epi32(
            _mm256_sub_epi32(_mm256_add_epi32(load8_u16(row.above + x), load8_u16(row.below + x)),
                             _mm256_add_epi32(load8_u16(row.green_above + x),
                                              load8_u16(row.green_below + x))), 1)));
        // Other sites: the missing colour from the four diagonals.
        const __m256i diag_sum = _mm256_add_epi32(
            _mm256_add_epi32(load8_u16(row.above + x - 1), load8_u16(row.above + x + 1)),
            _mm256_add_epi32(load8_u16(row.below + x - 1), load8_u16(row.below + x + 1)));
        const __m256i diag_green = _mm256_add_epi32(
            _mm256_add_epi32(load8_u16(row.green_above + x - 1), load8_u16(row.green_above + x + 1)),
            _mm256_add_epi32(load8_u16(row.green_below + x - 1), load8_u16(row.green_below + x + 1)));
        const __m256i diagonal = clip16(_mm256_add_epi32(g1, _mm256_srai_epi32(
            _mm256_add_epi32(_mm256_sub_epi32(diag_sum, diag_green), one), 2)));
        const __m256i own = _mm256_blendv_epi8(c1, along, green);         // the row colour
        const __m256i other = _mm256_blendv_epi8(diagonal, across, green);  // the other one
        const __m256i r = row.row_color == 0 ? own : other;
        const __m256i b = row.row_color == 0 ? other : own;
        store8_u16(row.red + x, r);
        store8_u16(row.blue + x, b);

        const __m256 rf = _mm256_cvtepi32_ps(r);
        const __m256 gf = _mm256_cvtepi32_ps(g1);
        const __m256 bf = _mm256_cvtepi32_ps(b);
        __m256 f[3];
        for (int i = 0; i < 3; ++i) {
            __m256 acc = half;
            acc = _mm256_add_ps(acc, _mm256_mul_ps(m[i][0], rf));
            acc = _mm256_add_ps(acc, _mm256_mul_ps(m[i][1], gf));
            acc = _mm256_add_ps(acc, _mm256_mul_ps(m[i][2], bf));
            f[i] = _mm256_i32gather_ps(row.cube_root, clip16(_mm256_cvttps_epi32(acc)), 4);
        }
        store8_i16(row.lab_l + x, _mm256_cvttps_epi32(
            _mm256_mul_ps(k64, _mm256_sub_ps(_mm256_mul_ps(k116, f[1]), k16))));
        store8_i16(row.lab_a + x, _mm256_cvttps_epi32(_mm256_mul_ps(k32000, _mm256_sub_ps(f[0], f[1]))));
        store8_i16(row.lab_b + x, _mm256_cvttps_epi32(_mm256_mul_ps(k12800, _mm256_sub_ps(f[1], f[2]))));
    }
    return x;
}

int homogeneity_row_avx2(const HomogeneityRow& row, int x, int x_end) {
    for (; x + 8 <= x_end; x += 8) {
        __m256i ldiff[2][4];
        __m256i abdiff[2][4];
        for (int d = 0; d < 2; ++d) {
            const int16_t* const* L = row.lab[d][0];
            const int16_t* const* A = row.lab[d][1];
            const int16_t* const* B = row.lab[d][2];
            const __m256i lc = load8_i16(L[1] + x);
            const __m256i ac = load8_i16(A[1] + x);
            const __m256i bc = load8_i16(B[1] + x);
            const int16_t* nl[4] = {L[1] + x - 1, L[1] + x + 1, L[0] + x, L[2] + x};
            const int16_t* na[4] = {A[1] + x - 1, A[1] + x + 1, A[0] + x, A[2] + x};
            const int16_t* nb[4] = {B[1] + x - 1, B[1] + x + 1, B[0] + x, B[2] + x};
            for (int i = 0; i < 4; ++i) {
                ldiff[d][i] = _mm256_abs_epi32(_mm256_sub_epi32(lc, load8_i16(nl[i])));
                const __m256i da = _mm256_sub_epi32(ac, load8_i16(na[i]));
                const __m256i db = _mm256_sub_epi32(bc, load8_i16(nb[i]));
                // Low 32 bits of each square, summed modulo 2^32.
                abdiff[d][i] = _mm256_add_epi32(_mm256_mullo_epi32(da, da), _mm256_mullo_epi32(db, db));
            }
        }
        const __m256i leps = _mm256_min_epu32(_mm256_max_epu32(ldiff[0][0], ldiff[0][1]),
                                              _mm256_max_epu32(ldiff[1][2], ldiff[1][3]));
        const __m256i abeps = _mm256_min_epu32(_mm256_max_epu32(abdiff[0][0], abdiff[0][1]),
                                               _mm256_max_epu32(abdiff[1][2], abdiff[1][3]));
        for (int d = 0; d < 2; ++d) {
            __m256i count = _mm256_setzero_si256();
            for (int i = 0; i < 4; ++i) {
                count = _mm256_sub_epi32(count, _mm256_and_si256(less_equal_u32(ldiff[d][i], leps),
                                                                 less_equal_u32(abdiff[d][i], abeps)));
            }
            const __m256i bytes = _mm256_packus_epi16(_mm256_packs_epi32(count, count),
                                                      _mm256_setzero_si256());
            const int lo = _mm256_extract_epi32(bytes, 0);
            const int hi = _mm256_extract_epi32(bytes, 4);
            uint8_t* out = row.homo[d] + x;
            for (int k = 0; k < 4; ++k) {
                out[k] = static_cast<uint8_t>(lo >> (8 * k));
                out[4 + k] = static_cast<uint8_t>(hi >> (8 * k));
            }
        }
    }
    return x;
}

int combine_row_avx2(const CombineRow& row, int x, int x_end) {
    alignas(32) uint16_t planes[3][16];
    for (; x + 16 <= x_end; x += 16) {
        __m128i score[2];
        for (int d = 0; d < 2; ++d) {
            __m128i s = _mm_setzero_si128();
            for (int k = 0; k < 3; ++k) {
                const uint8_t* h = row.homo[d][k] + x;
                s = _mm_add_epi8(s, _mm_loadu_si128(reinterpret_cast<const __m128i*>(h - 1)));
                s = _mm_add_epi8(s, _mm_loadu_si128(reinterpret_cast<const __m128i*>(h)));
                s = _mm_add_epi8(s, _mm_loadu_si128(reinterpret_cast<const __m128i*>(h + 1)));
            }
            score[d] = s;  // at most 36, so signed byte compares are exact
        }
        const __m256i vertical = _mm256_cvtepi8_epi16(_mm_cmpgt_epi8(score[1], score[0]));
        const __m256i tie = _mm256_cvtepi8_epi16(_mm_cmpeq_epi8(score[1], score[0]));
        const uint16_t* const* planes_in[3] = {row.red, row.green, row.blue};
        for (int c = 0; c < 3; ++c) {
            const __m256i h = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(planes_in[c][0] + x));
            const __m256i v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(planes_in[c][1] + x));
            const __m256i pick = _mm256_blendv_epi8(h, v, vertical);
            const __m256i mean = _mm256_add_epi16(_mm256_and_si256(h, v),
                                                  _mm256_srli_epi16(_mm256_xor_si256(h, v), 1));
            _mm256_store_si256(reinterpret_cast<__m256i*>(planes[c]), _mm256_blendv_epi8(pick, mean, tie));
        }
        uint16_t* out = row.rgb + 3 * x;
        for (int i = 0; i < 16; ++i) {
            out[3 * i] = planes[0][i];
            out[3 * i + 1] = planes[1][i];
            out[3 * i + 2] = planes[2][i];
        }
    }
    return x;
}

}  // namespace bayer_ahd_rows
}  // namespace openfocus

#else

namespace openfocus {
namespace bayer_ahd_rows {

int color_row_avx2(const ColorRow&, int x, int) { return x; }
int homogeneity_row_avx2(const HomogeneityRow&, int x, int) { return x; }
int combine_row_avx2(const CombineRow&, int x, int) { return x; }

}  // namespace bayer_ahd_rows
}  // namespace openfocus

#endif
