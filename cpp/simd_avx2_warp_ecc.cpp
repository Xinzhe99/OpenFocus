#include "simd_avx2_common.hpp"
#include "simd_dispatch.hpp"
#include "thread_scratch.hpp"

#include <algorithm>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

namespace openfocus {
namespace simd {

#if OPENFOCUS_X86_64

namespace {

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

void ecc_prepare_level_row_avx2(const float*, const float*, const float*, int, int, double, double, double, double, double, int, bool, bool, float*, float*, float*, double&, double*, double*, double*) {}
void ecc_ic_pass_all_in_row_p6_avx2(const float*, int, int, const float*, const float*, const float*, int, double, double, double, double, double, double, double, double&, double&, double&, double*) {}
void ecc_ic_pass_all_in_row_p8_avx2(const float*, int, int, const float*, const float*, const float*, int, double, double, double, double, double, double, double, double, double, double&, double&, double&, double*) {}
void lanczos4_interior_c3_u16_avx2(const uint16_t*, int64_t, const int16_t*, const uint16_t*, const float*, const int*, int, uint16_t*, const float*, bool, bool) {}
void lanczos4_interior_c3_u8_avx2(const uint8_t*, int64_t, const int16_t*, const uint16_t*, const int16_t*, const int*, int, uint8_t*, const float*, bool) {}
void lanczos4_block_positions_avx2(const double*, int64_t, int64_t, int, int16_t*, uint16_t*) {}
bool lanczos4_strips_c3_u16_avx2(const uint16_t*, int64_t, const int16_t*, const uint16_t*, const float*, const int*, int, uint16_t*, const float*, bool, bool) { return false; }

#endif

}  // namespace simd
}  // namespace openfocus
