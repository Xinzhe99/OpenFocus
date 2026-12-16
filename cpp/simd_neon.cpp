#include "simd_dispatch.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>

#if (defined(__aarch64__) || defined(_M_ARM64)) && (defined(__ARM_NEON) || defined(_M_ARM64))
#define OPENFOCUS_NEON_ARM 1
#include <arm_neon.h>
#else
#define OPENFOCUS_NEON_ARM 0
#endif

// The NEON kernels are only emitted when the target is ARM64 with NEON
// intrinsics available (baseline on aarch64; MSVC ARM64 implies NEON). On any
// other build the file compiles to forwarding stubs and use_neon() is false.
// Every float operation keeps multiply and add separate (vmulq_f32 + vaddq_f32,
// never vfmaq_f32) and CMake pins -ffp-contract=off / /fp:strict for this file,
// so each lane rounds exactly like the scalar, AVX2 and AVX-512 kernels.
#if OPENFOCUS_NEON_ARM
#define OPENFOCUS_NEON_COMPILED 1
#else
#define OPENFOCUS_NEON_COMPILED 0
#endif

namespace openfocus {
namespace simd {

bool use_neon() {
#if OPENFOCUS_NEON_COMPILED
    return !is_force_scalar();
#else
    return false;
#endif
}

#if OPENFOCUS_NEON_COMPILED

void pyr_up_horiz_1c_row_neon(
    const float* sr, float* dr, int64_t ix_start, int64_t pair_stop,
    float e0, float e1, float e2, float e3
) {
    const float32x4_t ve0 = vdupq_n_f32(e0);
    const float32x4_t ve1 = vdupq_n_f32(e1);
    const float32x4_t ve2 = vdupq_n_f32(e2);
    const float32x4_t ve3 = vdupq_n_f32(e3);
    int64_t x = ix_start;
    for (; x + 8 <= pair_stop; x += 8) {
        const int64_t left = x / 2 - 2;
        const float* p = sr + left;
        const float32x4_t s0 = vld1q_f32(p);
        const float32x4_t s1 = vld1q_f32(p + 1);
        const float32x4_t s2 = vld1q_f32(p + 2);
        const float32x4_t s3 = vld1q_f32(p + 3);
        const float32x4_t s4 = vld1q_f32(p + 4);
        const float32x4_t ve = vaddq_f32(
            vaddq_f32(vaddq_f32(vmulq_f32(s0, ve0), vmulq_f32(s1, ve1)),
                      vmulq_f32(s2, ve2)),
            vmulq_f32(s3, ve3));
        const float32x4_t vo = vaddq_f32(
            vaddq_f32(vaddq_f32(vmulq_f32(s1, ve3), vmulq_f32(s2, ve2)),
                      vmulq_f32(s3, ve1)),
            vmulq_f32(s4, ve0));
        const float32x4x2_t zipped = {ve, vo};
        vst2q_f32(dr + x, zipped);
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

void pyr_up_horiz_3c_row_neon(
    const float* sr, float* dr, int64_t ix_start, int64_t pair_stop,
    float e0, float e1, float e2, float e3
) {
    const float32x4_t ve0 = vdupq_n_f32(e0);
    const float32x4_t ve1 = vdupq_n_f32(e1);
    const float32x4_t ve2 = vdupq_n_f32(e2);
    const float32x4_t ve3 = vdupq_n_f32(e3);
    const float32x4_t vzero = vdupq_n_f32(0.0f);
    int64_t x = ix_start;
    for (; x + 4 <= pair_stop; x += 2) {
        const float* p = sr + (x / 2 - 2) * 3;
        const float32x4_t w0 = vld1q_f32(p);
        const float32x4_t w1 = vld1q_f32(p + 3);
        const float32x4_t w2 = vld1q_f32(p + 6);
        const float32x4_t w3 = vld1q_f32(p + 9);
        const float32x4_t w4 = vld1q_f32(p + 12);
        float32x4_t even = vmulq_f32(w0, ve0);
        even = vaddq_f32(even, vmulq_f32(w1, ve1));
        even = vaddq_f32(even, vmulq_f32(w2, ve2));
        even = vaddq_f32(vaddq_f32(even, vmulq_f32(w3, ve3)), vzero);
        float32x4_t odd = vaddq_f32(vzero, vmulq_f32(w1, ve3));
        odd = vaddq_f32(odd, vmulq_f32(w2, ve2));
        odd = vaddq_f32(odd, vmulq_f32(w3, ve1));
        odd = vaddq_f32(odd, vmulq_f32(w4, ve0));
        // Lanes 0-2 hold the two channels of pixels x and x+1.
        float* d = dr + x * 3;
        vst1q_f32(d, even);
        vst1q_lane_f32(d + 3, odd, 0);
        vst1q_lane_f32(d + 4, odd, 1);
        vst1q_lane_f32(d + 5, odd, 2);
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

static inline float32x4_t clamp_scalar_match_f32(float32x4_t v, float32x4_t lo, float32x4_t hi) {
    return vbslq_f32(vcgtq_f32(v, lo), vbslq_f32(vcltq_f32(v, hi), v, hi), lo);
}

void pyr_output_f32_to_u8_row_neon(const float* sr, uint8_t* dr, int64_t elems) {
    const float32x4_t v_zero = vdupq_n_f32(0.0f);
    const float32x4_t v_one = vdupq_n_f32(1.0f);
    const float32x4_t v_65535 = vdupq_n_f32(65535.0f);
    int64_t i = 0;
    for (; i + 16 <= elems; i += 16) {
        float32x4_t v0 = clamp_scalar_match_f32(vld1q_f32(sr + i), v_zero, v_one);
        float32x4_t v1 = clamp_scalar_match_f32(vld1q_f32(sr + i + 4), v_zero, v_one);
        float32x4_t v2 = clamp_scalar_match_f32(vld1q_f32(sr + i + 8), v_zero, v_one);
        float32x4_t v3 = clamp_scalar_match_f32(vld1q_f32(sr + i + 12), v_zero, v_one);
        const int32x4_t q0 = vshrq_n_s32(vcvtq_s32_f32(vmulq_f32(v0, v_65535)), 8);
        const int32x4_t q1 = vshrq_n_s32(vcvtq_s32_f32(vmulq_f32(v1, v_65535)), 8);
        const int32x4_t q2 = vshrq_n_s32(vcvtq_s32_f32(vmulq_f32(v2, v_65535)), 8);
        const int32x4_t q3 = vshrq_n_s32(vcvtq_s32_f32(vmulq_f32(v3, v_65535)), 8);
        vst1_u8(dr + i, vqmovun_s16(vqmovn_high_s32(vqmovn_s32(q0), q1)));
        vst1_u8(dr + i + 8, vqmovun_s16(vqmovn_high_s32(vqmovn_s32(q2), q3)));
    }
    for (; i < elems; ++i) {
        const float v = sr[i] < 0.0f ? 0.0f : (sr[i] > 1.0f ? 1.0f : sr[i]);
        dr[i] = static_cast<uint8_t>(static_cast<int32_t>(v * 65535.0f) >> 8);
    }
}

void pyr_output_f32_to_f32_row_neon(const float* sr, float* dr, int64_t elems) {
    constexpr float kInv257 = static_cast<float>(1.0 / 257.0);
    const float32x4_t v_zero = vdupq_n_f32(0.0f);
    const float32x4_t v_one = vdupq_n_f32(1.0f);
    const float32x4_t v_65535 = vdupq_n_f32(65535.0f);
    const float32x4_t v_inv257 = vdupq_n_f32(kInv257);
    int64_t i = 0;
    for (; i + 4 <= elems; i += 4) {
        float32x4_t v = vld1q_f32(sr + i);
        // Select-based clamp: NaN survives, matching the blendv kernels.
        v = vbslq_f32(vcltq_f32(v, v_zero), v_zero, v);
        v = vbslq_f32(vcgtq_f32(v, v_one), v_one, v);
        vst1q_f32(dr + i, vmulq_f32(vrndnq_f32(vmulq_f32(v, v_65535)), v_inv257));
    }
    for (; i < elems; ++i) {
        const float v = sr[i] < 0.0f ? 0.0f : (sr[i] > 1.0f ? 1.0f : sr[i]);
        dr[i] = std::nearbyintf(v * 65535.0f) * kInv257;
    }
}

void pyr_down_horiz_f32_3c_row_neon(
    const float* sr, float* h_row, int64_t ix_stop, float d0, float d1
) {
    const float32x4_t vd0 = vdupq_n_f32(d0);
    const float32x4_t vd1 = vdupq_n_f32(d1);
    const int64_t safe_stop = (ix_stop > 1) ? (ix_stop - 1) : 1;
    int64_t x = 1;
    for (; x + 1 < safe_stop; x += 2) {
        const float* p = sr + (2 * x - 1) * 3;
        const float32x4_t w0 = vld1q_f32(p);
        const float32x4_t w1 = vld1q_f32(p + 3);
        const float32x4_t w2 = vld1q_f32(p + 6);
        const float32x4_t w3 = vld1q_f32(p + 9);
        const float32x4_t w4 = vld1q_f32(p + 12);
        const float32x4_t w5 = vld1q_f32(p + 15);
        float32x4_t even = vmulq_f32(w0, vd0);
        even = vaddq_f32(even, vmulq_f32(w1, vd1));
        even = vaddq_f32(even, vmulq_f32(w2, vd1));
        even = vaddq_f32(even, vmulq_f32(w3, vd0));
        float32x4_t odd = vmulq_f32(w2, vd0);
        odd = vaddq_f32(odd, vmulq_f32(w3, vd1));
        odd = vaddq_f32(odd, vmulq_f32(w4, vd1));
        odd = vaddq_f32(odd, vmulq_f32(w5, vd0));
        float* dst = h_row + x * 3;
        vst1q_f32(dst, even);
        vst1q_lane_f32(dst + 3, odd, 0);
        vst1q_lane_f32(dst + 4, odd, 1);
        vst1q_lane_f32(dst + 5, odd, 2);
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

void quantize_f32_to_u16_row_neon(
    const float* sr, uint16_t* dr, int64_t elems, float scale_f32
) {
    const float32x4_t v_zero = vdupq_n_f32(0.0f);
    const float32x4_t v_255 = vdupq_n_f32(255.0f);
    const float32x4_t v_scale = vdupq_n_f32(scale_f32);
    const int32x4_t v_32768 = vdupq_n_s32(32768);
    const uint16x8_t v_xor = vdupq_n_u16(0x8000);
    int64_t i = 0;
    for (; i + 16 <= elems; i += 16) {
        float32x4_t v0 = clamp_scalar_match_f32(vld1q_f32(sr + i), v_zero, v_255);
        float32x4_t v1 = clamp_scalar_match_f32(vld1q_f32(sr + i + 4), v_zero, v_255);
        float32x4_t v2 = clamp_scalar_match_f32(vld1q_f32(sr + i + 8), v_zero, v_255);
        float32x4_t v3 = clamp_scalar_match_f32(vld1q_f32(sr + i + 12), v_zero, v_255);
        const int32x4_t q0 = vsubq_s32(vcvtq_s32_f32(vrndnq_f32(vmulq_f32(v0, v_scale))), v_32768);
        const int32x4_t q1 = vsubq_s32(vcvtq_s32_f32(vrndnq_f32(vmulq_f32(v1, v_scale))), v_32768);
        const int32x4_t q2 = vsubq_s32(vcvtq_s32_f32(vrndnq_f32(vmulq_f32(v2, v_scale))), v_32768);
        const int32x4_t q3 = vsubq_s32(vcvtq_s32_f32(vrndnq_f32(vmulq_f32(v3, v_scale))), v_32768);
        vst1q_u16(dr + i, veorq_u16(vreinterpretq_u16_s16(vqmovn_high_s32(vqmovn_s32(q0), q1)), v_xor));
        vst1q_u16(dr + i + 8, veorq_u16(vreinterpretq_u16_s16(vqmovn_high_s32(vqmovn_s32(q2), q3)), v_xor));
    }
    for (; i < elems; ++i) {
        const float s = sr[i];
        const float c = (s > 0.0f) ? (s < 255.0f ? s : 255.0f) : 0.0f;
        dr[i] = static_cast<uint16_t>(std::nearbyintf(c * scale_f32));
    }
}

void quantize_f32_to_u8_row_neon(const float* sr, uint8_t* dr, int64_t elems) {
    const float32x4_t v_zero = vdupq_n_f32(0.0f);
    const float32x4_t v_255 = vdupq_n_f32(255.0f);
    int64_t i = 0;
    for (; i + 16 <= elems; i += 16) {
        float32x4_t v0 = clamp_scalar_match_f32(vld1q_f32(sr + i), v_zero, v_255);
        float32x4_t v1 = clamp_scalar_match_f32(vld1q_f32(sr + i + 4), v_zero, v_255);
        float32x4_t v2 = clamp_scalar_match_f32(vld1q_f32(sr + i + 8), v_zero, v_255);
        float32x4_t v3 = clamp_scalar_match_f32(vld1q_f32(sr + i + 12), v_zero, v_255);
        const int32x4_t q0 = vcvtq_s32_f32(vrndnq_f32(v0));
        const int32x4_t q1 = vcvtq_s32_f32(vrndnq_f32(v1));
        const int32x4_t q2 = vcvtq_s32_f32(vrndnq_f32(v2));
        const int32x4_t q3 = vcvtq_s32_f32(vrndnq_f32(v3));
        vst1_u8(dr + i, vqmovun_s16(vqmovn_high_s32(vqmovn_s32(q0), q1)));
        vst1_u8(dr + i + 8, vqmovun_s16(vqmovn_high_s32(vqmovn_s32(q2), q3)));
    }
    for (; i < elems; ++i) {
        const float s = sr[i];
        const float c = (s > 0.0f) ? (s < 255.0f ? s : 255.0f) : 0.0f;
        dr[i] = static_cast<uint8_t>(std::nearbyintf(c));
    }
}

void pyr_down_vertical_row_f32_neon(
    const float* p0, const float* p1, const float* p2, const float* p3,
    float* dst, int64_t elems, float d0, float d1
) {
    const float32x4_t vd0 = vdupq_n_f32(d0);
    const float32x4_t vd1 = vdupq_n_f32(d1);
    int64_t i = 0;
    for (; i + 4 <= elems; i += 4) {
        float32x4_t v = vmulq_f32(vld1q_f32(p0 + i), vd0);
        v = vaddq_f32(v, vmulq_f32(vld1q_f32(p1 + i), vd1));
        v = vaddq_f32(v, vmulq_f32(vld1q_f32(p2 + i), vd1));
        vst1q_f32(dst + i, vaddq_f32(v, vmulq_f32(vld1q_f32(p3 + i), vd0)));
    }
    for (; i < elems; ++i) {
        float v = p0[i] * d0;
        v += p1[i] * d1;
        v += p2[i] * d1;
        dst[i] = v + p3[i] * d0;
    }
}

void pyr_reconstruct_row_f32_neon(
    const float* hr0, const float* hr1, const float* hr2, const float* hr3, const float* hr4,
    float* tr, int64_t elems,
    float w0, float w1, float w2, float w3, float w4, float
) {
    const float32x4_t vw0 = vdupq_n_f32(w0);
    const float32x4_t vw1 = vdupq_n_f32(w1);
    const float32x4_t vw2 = vdupq_n_f32(w2);
    const float32x4_t vw3 = vdupq_n_f32(w3);
    const float32x4_t vw4 = vdupq_n_f32(w4);
    const float32x4_t vzero = vdupq_n_f32(0.0f);
    int64_t i = 0;
    if (w4 == 0.0f) {
        for (; i + 4 <= elems; i += 4) {
            float32x4_t lo = vaddq_f32(vmulq_f32(vld1q_f32(hr0 + i), vw0),
                                       vmulq_f32(vld1q_f32(hr1 + i), vw1));
            lo = vaddq_f32(lo, vmulq_f32(vld1q_f32(hr2 + i), vw2));
            lo = vaddq_f32(vaddq_f32(lo, vmulq_f32(vld1q_f32(hr3 + i), vw3)), vzero);
            vst1q_f32(tr + i, vaddq_f32(vld1q_f32(tr + i), lo));
        }
    } else {
        for (; i + 4 <= elems; i += 4) {
            float32x4_t lo = vaddq_f32(vzero, vmulq_f32(vld1q_f32(hr1 + i), vw1));
            lo = vaddq_f32(lo, vmulq_f32(vld1q_f32(hr2 + i), vw2));
            lo = vaddq_f32(lo, vmulq_f32(vld1q_f32(hr3 + i), vw3));
            lo = vaddq_f32(lo, vmulq_f32(vld1q_f32(hr4 + i), vw4));
            vst1q_f32(tr + i, vaddq_f32(vld1q_f32(tr + i), lo));
        }
    }
    for (; i < elems; ++i) {
        float lo = (w4 == 0.0f)
            ? (((hr0[i] * w0 + hr1[i] * w1) + hr2[i] * w2) + hr3[i] * w3 + 0.0f)
            : (((0.0f + hr1[i] * w1) + hr2[i] * w2) + hr3[i] * w3 + hr4[i] * w4);
        tr[i] = tr[i] + lo;
    }
}

bool pyr_any_gt_u16_neon(const uint16_t* wr, const uint16_t* br, int64_t width) {
    int64_t x = 0;
    for (; x + 8 <= width; x += 8) {
        if (vmaxvq_u16(vcgtq_u16(vld1q_u16(wr + x), vld1q_u16(br + x))) != 0) {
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

void pyr_merge_f32_3c_row_neon(
    const uint16_t* wr, uint16_t* br, uint16_t* win_row,
    const float* dr, float* ar, int64_t width, uint16_t index
) {
    int64_t x = 0;
    for (; x + 8 <= width; x += 8) {
        if (vmaxvq_u16(vcgtq_u16(vld1q_u16(wr + x), vld1q_u16(br + x))) == 0) {
            continue;
        }
        for (int64_t k = x; k < x + 8; ++k) {
            const uint16_t wval = wr[k];
            if (wval > br[k]) {
                br[k] = wval;
                if (win_row != nullptr) {
                    win_row[k] = index;
                }
                const int64_t off = k * 3;
                ar[off] = dr[off];
                ar[off + 1] = dr[off + 1];
                ar[off + 2] = dr[off + 2];
            }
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

uint64_t sum_u8_row_neon(const uint8_t* p, int64_t n) {
    uint64x2_t acc = vdupq_n_u64(0);
    int64_t i = 0;
    for (; i + 16 <= n; i += 16) {
        uint16x8_t s16 = vpaddlq_u8(vld1q_u8(p + i));
        uint32x4_t s32 = vpaddlq_u16(s16);
        acc = vpadalq_u32(acc, s32);
    }
    uint64_t total = vaddvq_u64(acc);
    for (; i < n; ++i) {
        total += p[i];
    }
    return total;
}

uint64_t sum_u16_row_neon(const uint16_t* p, int64_t n) {
    uint64x2_t acc = vdupq_n_u64(0);
    int64_t i = 0;
    for (; i + 8 <= n; i += 8) {
        uint32x4_t s32 = vpaddlq_u16(vld1q_u16(p + i));
        acc = vpadalq_u32(acc, s32);
    }
    uint64_t total = vaddvq_u64(acc);
    for (; i < n; ++i) {
        total += p[i];
    }
    return total;
}

void exposure_gain_f32_row_neon(
    const float* sr, float* dr, int64_t elems, float gain, float limit
) {
    const float32x4_t v_zero = vdupq_n_f32(0.0f);
    const float32x4_t v_lim = vdupq_n_f32(limit);
    const float32x4_t v_gain = vdupq_n_f32(gain);
    int64_t i = 0;
    for (; i + 4 <= elems; i += 4) {
        vst1q_f32(dr + i, clamp_scalar_match_f32(vmulq_f32(vld1q_f32(sr + i), v_gain), v_zero, v_lim));
    }
    for (; i < elems; ++i) {
        dr[i] = std::clamp(sr[i] * gain, 0.0f, limit);
    }
}

void exposure_gain_u8_row_neon(
    const uint8_t* sr, uint8_t* dr, int64_t elems, float gain, float limit
) {
    const float32x4_t v_zero = vdupq_n_f32(0.0f);
    const float32x4_t v_lim = vdupq_n_f32(limit);
    const float32x4_t v_gain = vdupq_n_f32(gain);
    int64_t i = 0;
    for (; i + 8 <= elems; i += 8) {
        uint16x8_t u16 = vmovl_u8(vld1_u8(sr + i));
        float32x4_t f0 = clamp_scalar_match_f32(vmulq_f32(vcvtq_f32_u32(vmovl_u16(vget_low_u16(u16))), v_gain), v_zero, v_lim);
        float32x4_t f1 = clamp_scalar_match_f32(vmulq_f32(vcvtq_f32_u32(vmovl_high_u16(u16)), v_gain), v_zero, v_lim);
        int32x4_t q0 = vcvtq_s32_f32(vrndnq_f32(f0));
        int32x4_t q1 = vcvtq_s32_f32(vrndnq_f32(f1));
        vst1_u8(dr + i, vqmovun_s16(vqmovn_high_s32(vqmovn_s32(q0), q1)));
    }
    for (; i < elems; ++i) {
        const float v = std::clamp(static_cast<float>(sr[i]) * gain, 0.0f, limit);
        dr[i] = static_cast<uint8_t>(std::nearbyintf(v));
    }
}

void exposure_gain_u16_row_neon(
    const uint16_t* sr, uint16_t* dr, int64_t elems, float gain, float limit
) {
    const float32x4_t v_zero = vdupq_n_f32(0.0f);
    const float32x4_t v_lim = vdupq_n_f32(limit);
    const float32x4_t v_gain = vdupq_n_f32(gain);
    const int32x4_t v_32768 = vdupq_n_s32(32768);
    const uint16x8_t v_xor = vdupq_n_u16(0x8000);
    int64_t i = 0;
    for (; i + 8 <= elems; i += 8) {
        uint16x8_t u16 = vld1q_u16(sr + i);
        float32x4_t f0 = clamp_scalar_match_f32(vmulq_f32(vcvtq_f32_u32(vmovl_u16(vget_low_u16(u16))), v_gain), v_zero, v_lim);
        float32x4_t f1 = clamp_scalar_match_f32(vmulq_f32(vcvtq_f32_u32(vmovl_high_u16(u16)), v_gain), v_zero, v_lim);
        int32x4_t q0 = vsubq_s32(vcvtq_s32_f32(vrndnq_f32(f0)), v_32768);
        int32x4_t q1 = vsubq_s32(vcvtq_s32_f32(vrndnq_f32(f1)), v_32768);
        vst1q_u16(dr + i, veorq_u16(vreinterpretq_u16_s16(vqmovn_high_s32(vqmovn_s32(q0), q1)), v_xor));
    }
    for (; i < elems; ++i) {
        const float v = std::clamp(static_cast<float>(sr[i]) * gain, 0.0f, limit);
        dr[i] = static_cast<uint16_t>(std::nearbyintf(v));
    }
}

void align_gray16_rgb_row_neon(
    const void* src, bool is_u8, uint16_t* dst, int64_t w, int64_t src_px_stride
) {
    if (is_u8) {
        const uint8_t* sp = static_cast<const uint8_t*>(src);
        int64_t x = 0;
        if (src_px_stride == 3) {
            for (; x + 16 <= w; x += 16) {
                uint8x16x3_t rgb = vld3q_u8(sp + x * 3);
                uint16x8_t lo = vaddw_u8(vaddl_u8(vget_low_u8(rgb.val[0]), vget_low_u8(rgb.val[1])), vget_low_u8(rgb.val[2]));
                uint16x8_t hi = vaddw_high_u8(vaddl_high_u8(rgb.val[0], rgb.val[1]), rgb.val[2]);
                uint16x8_t dlo = vshrn_high_n_u32(vshrn_n_u32(vmull_n_u16(vget_low_u16(lo), 21846u), 16),
                                                  vmull_high_n_u16(lo, 21846u), 16);
                uint16x8_t dhi = vshrn_high_n_u32(vshrn_n_u32(vmull_n_u16(vget_low_u16(hi), 21846u), 16),
                                                  vmull_high_n_u16(hi, 21846u), 16);
                vst1q_u16(dst + x, vshlq_n_u16(dlo, 8));
                vst1q_u16(dst + x + 8, vshlq_n_u16(dhi, 8));
            }
        } else if (src_px_stride == 4) {
            for (; x + 16 <= w; x += 16) {
                uint8x16x4_t rgba = vld4q_u8(sp + x * 4);
                uint16x8_t lo = vaddw_u8(vaddl_u8(vget_low_u8(rgba.val[0]), vget_low_u8(rgba.val[1])), vget_low_u8(rgba.val[2]));
                uint16x8_t hi = vaddw_high_u8(vaddl_high_u8(rgba.val[0], rgba.val[1]), rgba.val[2]);
                uint16x8_t dlo = vshrn_high_n_u32(vshrn_n_u32(vmull_n_u16(vget_low_u16(lo), 21846u), 16),
                                                  vmull_high_n_u16(lo, 21846u), 16);
                uint16x8_t dhi = vshrn_high_n_u32(vshrn_n_u32(vmull_n_u16(vget_low_u16(hi), 21846u), 16),
                                                  vmull_high_n_u16(hi, 21846u), 16);
                vst1q_u16(dst + x, vshlq_n_u16(dlo, 8));
                vst1q_u16(dst + x + 8, vshlq_n_u16(dhi, 8));
            }
        }
        for (; x < w; ++x) {
            const uint8_t* p = sp + x * src_px_stride;
            const uint32_t s = static_cast<uint32_t>(p[0]) + p[1] + p[2];
            dst[x] = static_cast<uint16_t>((s / 3u) << 8u);
        }
    } else {
        const uint16_t* sp = static_cast<const uint16_t*>(src);
        for (int64_t x = 0; x < w; ++x) {
            const uint16_t* p = sp + x * src_px_stride;
            const uint32_t s = static_cast<uint32_t>(p[0]) + p[1] + p[2];
            dst[x] = static_cast<uint16_t>(s / 3u);
        }
    }
}

void align_fast_downsize_u16_row_neon(
    const uint16_t* r0, const uint16_t* r1, uint16_t* dst, int64_t ow, int64_t w
) {
    int64_t ox = 0;
    const int64_t vec_stop = std::min(ow, w / 2);
    for (; ox + 4 <= vec_stop; ox += 4) {
        uint16x8_t a = vld1q_u16(r0 + 2 * ox);
        uint16x8_t b = vld1q_u16(r1 + 2 * ox);
        uint32x4_t sum = vaddq_u32(vpaddlq_u16(a), vpaddlq_u16(b));
        vst1_u16(dst + ox, vrshrn_n_u32(sum, 2));
    }
    for (; ox < ow; ++ox) {
        const int64_t x0 = 2 * ox;
        const int64_t x1 = (x0 + 1 < w) ? (x0 + 1) : (w - 1);
        const uint32_t tot = (static_cast<uint32_t>(r0[x0]) + r0[x1]
                            + r1[x0] + r1[x1] + 2u) >> 2u;
        dst[ox] = static_cast<uint16_t>(tot);
    }
}

#else

void pyr_up_horiz_1c_row_neon(
    const float* sr, float* dr, int64_t ix_start, int64_t pair_stop,
    float e0, float e1, float e2, float e3
) {
    pyr_up_horiz_1c_row_avx2(sr, dr, ix_start, pair_stop, e0, e1, e2, e3);
}

void pyr_up_horiz_3c_row_neon(
    const float* sr, float* dr, int64_t ix_start, int64_t pair_stop,
    float e0, float e1, float e2, float e3
) {
    pyr_up_horiz_3c_row_avx2(sr, dr, ix_start, pair_stop, e0, e1, e2, e3);
}

void pyr_output_f32_to_u8_row_neon(const float* sr, uint8_t* dr, int64_t elems) {
    pyr_output_f32_to_u8_row_avx2(sr, dr, elems);
}

void pyr_output_f32_to_f32_row_neon(const float* sr, float* dr, int64_t elems) {
    pyr_output_f32_to_f32_row_avx2(sr, dr, elems);
}

void pyr_down_horiz_f32_3c_row_neon(
    const float* sr, float* h_row, int64_t ix_stop, float d0, float d1
) {
    pyr_down_horiz_f32_3c_row_avx2(sr, h_row, ix_stop, d0, d1);
}

void quantize_f32_to_u16_row_neon(
    const float* sr, uint16_t* dr, int64_t elems, float scale_f32
) {
    quantize_f32_to_u16_row_avx2(sr, dr, elems, scale_f32);
}

void quantize_f32_to_u8_row_neon(const float* sr, uint8_t* dr, int64_t elems) {
    quantize_f32_to_u8_row_avx2(sr, dr, elems);
}

void pyr_down_vertical_row_f32_neon(
    const float* p0, const float* p1, const float* p2, const float* p3,
    float* dst, int64_t elems, float d0, float d1
) {
    pyr_down_vertical_row_f32_avx2(p0, p1, p2, p3, dst, elems, d0, d1);
}

void pyr_reconstruct_row_f32_neon(
    const float* hr0, const float* hr1, const float* hr2, const float* hr3, const float* hr4,
    float* tr, int64_t elems,
    float w0, float w1, float w2, float w3, float w4, float point_one
) {
    pyr_reconstruct_row_f32_avx2(hr0, hr1, hr2, hr3, hr4, tr, elems, w0, w1, w2, w3, w4, point_one);
}

bool pyr_any_gt_u16_neon(const uint16_t* wr, const uint16_t* br, int64_t width) {
    return pyr_any_gt_u16_avx2(wr, br, width);
}

void pyr_merge_f32_3c_row_neon(
    const uint16_t* wr, uint16_t* br, uint16_t* win_row,
    const float* dr, float* ar, int64_t width, uint16_t index
) {
    pyr_merge_f32_3c_row_avx2(wr, br, win_row, dr, ar, width, index);
}

uint64_t sum_u8_row_neon(const uint8_t* p, int64_t n) {
    return sum_u8_row_avx2(p, n);
}

uint64_t sum_u16_row_neon(const uint16_t* p, int64_t n) {
    return sum_u16_row_avx2(p, n);
}

void exposure_gain_f32_row_neon(
    const float* sr, float* dr, int64_t elems, float gain, float limit
) {
    exposure_gain_f32_row_avx2(sr, dr, elems, gain, limit);
}

void exposure_gain_u8_row_neon(
    const uint8_t* sr, uint8_t* dr, int64_t elems, float gain, float limit
) {
    exposure_gain_u8_row_avx2(sr, dr, elems, gain, limit);
}

void exposure_gain_u16_row_neon(
    const uint16_t* sr, uint16_t* dr, int64_t elems, float gain, float limit
) {
    exposure_gain_u16_row_avx2(sr, dr, elems, gain, limit);
}

void align_gray16_rgb_row_neon(
    const void* src, bool is_u8, uint16_t* dst, int64_t w, int64_t src_px_stride
) {
    align_gray16_rgb_row_avx2(src, is_u8, dst, w, src_px_stride);
}

void align_fast_downsize_u16_row_neon(
    const uint16_t* r0, const uint16_t* r1, uint16_t* dst, int64_t ow, int64_t w
) {
    align_fast_downsize_u16_row_avx2(r0, r1, dst, ow, w);
}

#endif

}  // namespace simd
}  // namespace openfocus