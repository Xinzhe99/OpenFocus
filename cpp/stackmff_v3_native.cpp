#include "stackmff_native.hpp"
#include "gpu_opencl_runtime.hpp"
#include "onnx_mini_loader.hpp"
#include "thread_pool.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace openfocus::stackmff {

namespace {

using openfocus::gpu::OpenClContext;
using openfocus::gpu::OpenClLibrary;
using openfocus::onnx_mini::TensorF32;

struct FileKey {
    std::string path;
    uint64_t size = 0;
    int64_t mtime = 0;
    bool operator==(const FileKey& o) const {
        return size == o.size && mtime == o.mtime && path == o.path;
    }
};

FileKey make_file_key(const std::string& path) {
    FileKey k;
    k.path = path;
    std::error_code ec;
    const auto fs_path = std::filesystem::u8path(path);
    auto st_size = std::filesystem::file_size(fs_path, ec);
    if (!ec) k.size = static_cast<uint64_t>(st_size);
    auto st_time = std::filesystem::last_write_time(fs_path, ec);
    if (!ec) k.mtime = static_cast<int64_t>(st_time.time_since_epoch().count());
    return k;
}

void require_elems(const TensorF32& t, size_t expected, const char* what) {
    if (t.data.size() < expected) {
        throw std::runtime_error(
            std::string("Invalid StackMFFLoop V1-V3 initializer '") + what
            + "': expected at least " + std::to_string(expected)
            + " floats, got " + std::to_string(t.data.size()));
    }
}

void validate_v3_initializers(const std::vector<TensorF32>& inits) {
    if (inits.size() != 108) throw std::runtime_error("Expected 108 initializers for StackMFFLoop V1-V3");
    require_elems(inits[0], 48u * 16u, "stem_w");
    require_elems(inits[1], 48u, "stem_b");
    require_elems(inits[2], 48u, "stem_ln_w");
    require_elems(inits[3], 48u, "stem_ln_b");

    auto check_block_biases = [&](int b_base, const char* label) {
        require_elems(inits[b_base + 0], 48u, label);
        require_elems(inits[b_base + 1], 48u, label);
        require_elems(inits[b_base + 2], 144u, label);
        require_elems(inits[b_base + 3], 48u, label);
        require_elems(inits[b_base + 4], 48u, label);
        require_elems(inits[b_base + 5], 48u, label);
        require_elems(inits[b_base + 6], 96u, label);
        require_elems(inits[b_base + 7], 48u, label);
    };
    auto check_intra = [&](int b_base, int w_base, const char* label) {
        check_block_biases(b_base, label);
        require_elems(inits[w_base + 0], 48u * 144u, label);
        require_elems(inits[w_base + 1], 3u * 64u * 64u, label);
        require_elems(inits[w_base + 2], 48u * 48u, label);
        require_elems(inits[w_base + 3], 48u * 96u, label);
        require_elems(inits[w_base + 4], 96u * 48u, label);
    };
    auto check_inter = [&](int b_base, int w_base, const char* label) {
        check_block_biases(b_base, label);
        require_elems(inits[w_base + 0], 48u * 144u, label);
        require_elems(inits[w_base + 1], 48u * 48u, label);
        require_elems(inits[w_base + 2], 48u * 96u, label);
        require_elems(inits[w_base + 3], 96u * 48u, label);
    };

    check_intra(4, 71, "u4a.intra_a");   check_inter(20, 76, "u4a.inter_a");
    check_intra(12, 80, "u4a.intra_b");  check_inter(28, 85, "u4a.inter_b");
    check_intra(36, 89, "u4b.intra_a");  check_inter(52, 94, "u4b.inter_a");
    check_intra(44, 98, "u4b.intra_b");  check_inter(60, 103, "u4b.inter_b");

    require_elems(inits[68], 48u, "head_ln_w");
    require_elems(inits[69], 48u, "head_ln_b");
    require_elems(inits[70], 16u, "head_b");
    require_elems(inits[107], 48u * 16u, "head_w");
}

// ============================================================================
// OpenCL 1.2 Flash-Window-Attention GPU Backend for StackMFF V1 / V2 / V3
// ============================================================================

static const char* kV3ClSource = R"CL(
inline float fast_gelu_f(float x) {
    float ax = fabs(x) * 0.7071067811865475f;
    float t = native_recip(fma(0.3275911f, ax, 1.0f));
    float p = fma(t, fma(t, fma(t, fma(t, 1.061405429f, -1.453152027f), 1.421413741f), -0.284496736f), 0.254829592f) * t;
    float e = fma(-p, native_exp(-ax * ax), 1.0f);
    return 0.5f * x * (1.0f + copysign(e, x));
}
inline float4 fast_gelu_f4(float4 x) {
    return (float4)(fast_gelu_f(x.x), fast_gelu_f(x.y), fast_gelu_f(x.z), fast_gelu_f(x.w));
}

__kernel void v3_stem_ln_f4(
    __global const float* in_nhw,
    __global const float4* W,
    __global const float4* B,
    __global const float4* ln_w,
    __global const float4* ln_b,
    __global float4* out_nhwc,
    const int Bc, const int H, const int Ww,
    const int h, const int w, const int reflect_pad, const int out_tok_off)
{
    __local float s_sum[16][12];
    __local float s_var[16][12];
    int c4 = get_local_id(0);
    int ly = get_local_id(1);
    int tok = get_group_id(0) * 16 + ly;
    int total = Bc * h * w;
    float4 val = (float4)(0.0f);
    if (tok < total) {
        int x = tok % w;
        int t = tok / w;
        int y = t % h;
        int n = t / h;
        int fbase = n * H * Ww;
        val = B[c4];
        for (int ky = 0; ky < 4; ++ky) {
            int iy = y * 4 + ky;
            if (iy >= H) iy = reflect_pad ? (2 * H - 2 - iy) : (H - 1);
            int row = fbase + iy * Ww;
            for (int kx = 0; kx < 4; ++kx) {
                int ix = x * 4 + kx;
                if (ix >= Ww) ix = reflect_pad ? (2 * Ww - 2 - ix) : (Ww - 1);
                float px = in_nhw[row + ix];
                val = fma((float4)(px), W[(ky * 4 + kx) * 12 + c4], val);
            }
        }
    }
    s_sum[ly][c4] = val.x + val.y + val.z + val.w;
    barrier(CLK_LOCAL_MEM_FENCE);
    float mean = 0.0f;
    for (int i = 0; i < 12; ++i) mean += s_sum[ly][i];
    mean *= (1.0f / 48.0f);
    float4 d = val - (float4)(mean);
    s_var[ly][c4] = dot(d, d);
    barrier(CLK_LOCAL_MEM_FENCE);
    float var = 0.0f;
    for (int i = 0; i < 12; ++i) var += s_var[ly][i];
    float inv = native_rsqrt(var * (1.0f / 48.0f) + 1e-5f);
    if (tok < total) {
        out_nhwc[(out_tok_off + tok) * 12 + c4] = fma(d * inv, ln_w[c4], ln_b[c4]);
    }
}

__kernel void v3_ln48_f4(
    __global const float4* in,
    __global const float4* w,
    __global const float4* b,
    __global float4* out,
    const int M, const int in_tok_off)
{
    __local float s_sum[16][12];
    __local float s_var[16][12];
    int c4 = get_local_id(0);
    int ly = get_local_id(1);
    int m = get_group_id(0) * 16 + ly;
    float4 val = (m < M) ? in[(in_tok_off + m) * 12 + c4] : (float4)(0.0f);
    s_sum[ly][c4] = val.x + val.y + val.z + val.w;
    barrier(CLK_LOCAL_MEM_FENCE);
    float mean = 0.0f;
    for (int i = 0; i < 12; ++i) mean += s_sum[ly][i];
    mean *= (1.0f / 48.0f);
    float4 d = val - (float4)(mean);
    s_var[ly][c4] = dot(d, d);
    barrier(CLK_LOCAL_MEM_FENCE);
    float var = 0.0f;
    for (int i = 0; i < 12; ++i) var += s_var[ly][i];
    float inv = native_rsqrt(var * (1.0f / 48.0f) + 1e-5f);
    if (m < M) out[m * 12 + c4] = fma(d * inv, w[c4], b[c4]);
}

__kernel void v3_ln_roll_win_f4(
    __global const float4* in,
    __global const float4* w,
    __global const float4* b,
    __global float4* out_win,
    const int Bc, const int h, const int ww, const int s, const int x_tok_off)
{
    __local float s_sum[16][12];
    __local float s_var[16][12];
    int c4 = get_local_id(0);
    int ly = get_local_id(1);
    int dst_tok = get_group_id(0) * 16 + ly;
    int total = Bc * h * ww;
    float4 val = (float4)(0.0f);
    if (dst_tok < total) {
        int nWw = ww >> 3;
        int nWh = h >> 3;
        int t_in_w = dst_tok & 63;
        int win_global = dst_tok >> 6;
        int nW = nWh * nWw;
        int n = win_global / nW;
        int win_id = win_global - n * nW;
        int wy = win_id / nWw;
        int wx = win_id - wy * nWw;
        int ry = (wy << 3) + (t_in_w >> 3);
        int rx = (wx << 3) + (t_in_w & 7);
        int sy = ry + s; if (sy >= h) sy -= h;
        int sx = rx + s; if (sx >= ww) sx -= ww;
        int src_tok = x_tok_off + (n * h + sy) * ww + sx;
        val = in[src_tok * 12 + c4];
    }
    s_sum[ly][c4] = val.x + val.y + val.z + val.w;
    barrier(CLK_LOCAL_MEM_FENCE);
    float mean = 0.0f;
    for (int i = 0; i < 12; ++i) mean += s_sum[ly][i];
    mean *= (1.0f / 48.0f);
    float4 d = val - (float4)(mean);
    s_var[ly][c4] = dot(d, d);
    barrier(CLK_LOCAL_MEM_FENCE);
    float var = 0.0f;
    for (int i = 0; i < 12; ++i) var += s_var[ly][i];
    float inv = native_rsqrt(var * (1.0f / 48.0f) + 1e-5f);
    if (dst_tok < total) {
        out_win[dst_tok * 12 + c4] = fma(d * inv, w[c4], b[c4]);
    }
}

__kernel void v3_unwin_res_ln2_f4(
    __global const float4* proj_win,
    __global float4* x_inout,
    __global const float4* ln2_w,
    __global const float4* ln2_b,
    __global float4* out_ln2,
    const int Bc, const int h, const int ww, const int s, const int x_tok_off)
{
    __local float s_sum[16][12];
    __local float s_var[16][12];
    int c4 = get_local_id(0);
    int ly = get_local_id(1);
    int tok = get_group_id(0) * 16 + ly;
    int total = Bc * h * ww;
    float4 val = (float4)(0.0f);
    if (tok < total) {
        int sx = tok % ww;
        int t = tok / ww;
        int sy = t % h;
        int n = t / h;
        int ry = sy - s; if (ry < 0) ry += h;
        int rx = sx - s; if (rx < 0) rx += ww;
        int nWw = ww >> 3;
        int nW = (h >> 3) * nWw;
        int win_id = (ry >> 3) * nWw + (rx >> 3);
        int t_in_w = ((ry & 7) << 3) + (rx & 7);
        int win_tok = (n * nW + win_id) * 64 + t_in_w;
        int x_idx = (x_tok_off + tok) * 12 + c4;
        val = x_inout[x_idx] + proj_win[win_tok * 12 + c4];
        x_inout[x_idx] = val;
    }
    s_sum[ly][c4] = val.x + val.y + val.z + val.w;
    barrier(CLK_LOCAL_MEM_FENCE);
    float mean = 0.0f;
    for (int i = 0; i < 12; ++i) mean += s_sum[ly][i];
    mean *= (1.0f / 48.0f);
    float4 d = val - (float4)(mean);
    s_var[ly][c4] = dot(d, d);
    barrier(CLK_LOCAL_MEM_FENCE);
    float var = 0.0f;
    for (int i = 0; i < 12; ++i) var += s_var[ly][i];
    float inv = native_rsqrt(var * (1.0f / 48.0f) + 1e-5f);
    if (tok < total) {
        out_ln2[tok * 12 + c4] = fma(d * inv, ln2_w[c4], ln2_b[c4]);
    }
}

__kernel void v3_gemm_f4(
    __global const float4* X,
    __global const float4* W,
    __global const float4* B,
    __global const float4* res,
    __global float4* Y,
    const int M, const int K4, const int N4,
    const int apply_gelu, const int add_res, const int y_row_off)
{
    __local float4 As[64][12];
    __local float4 Bs[48][12];

    int lx = get_local_id(0);
    int ly = get_local_id(1);
    int n4 = get_group_id(1) * 12 + lx;
    int gy = get_group_id(0) * 64;
    int m0 = gy + ly, m1 = m0 + 16, m2 = m0 + 32, m3 = m0 + 48;

    float4 a0 = (n4 < N4) ? B[n4] : (float4)(0.0f);
    float4 a1 = a0, a2 = a0, a3 = a0;

    for (int kt4 = 0; kt4 < K4; kt4 += 12) {
        int k4 = kt4 + lx;
        As[ly + 0][lx]  = (m0 < M && k4 < K4) ? X[m0 * K4 + k4] : (float4)(0.0f);
        As[ly + 16][lx] = (m1 < M && k4 < K4) ? X[m1 * K4 + k4] : (float4)(0.0f);
        As[ly + 32][lx] = (m2 < M && k4 < K4) ? X[m2 * K4 + k4] : (float4)(0.0f);
        As[ly + 48][lx] = (m3 < M && k4 < K4) ? X[m3 * K4 + k4] : (float4)(0.0f);

        int kb0 = kt4 * 4 + ly;
        int kb1 = kb0 + 16;
        int kb2 = kb0 + 32;
        int kmax = K4 * 4;
        Bs[ly + 0][lx]  = (kb0 < kmax && n4 < N4) ? W[kb0 * N4 + n4] : (float4)(0.0f);
        Bs[ly + 16][lx] = (kb1 < kmax && n4 < N4) ? W[kb1 * N4 + n4] : (float4)(0.0f);
        Bs[ly + 32][lx] = (kb2 < kmax && n4 < N4) ? W[kb2 * N4 + n4] : (float4)(0.0f);
        barrier(CLK_LOCAL_MEM_FENCE);

        int jlim = min(12, K4 - kt4);
        for (int j = 0; j < jlim; ++j) {
            float4 x0 = As[ly + 0][j], x1 = As[ly + 16][j], x2 = As[ly + 32][j], x3 = As[ly + 48][j];
            float4 b0 = Bs[j * 4 + 0][lx], b1 = Bs[j * 4 + 1][lx], b2 = Bs[j * 4 + 2][lx], b3 = Bs[j * 4 + 3][lx];
            a0 = fma((float4)(x0.x), b0, a0); a1 = fma((float4)(x1.x), b0, a1); a2 = fma((float4)(x2.x), b0, a2); a3 = fma((float4)(x3.x), b0, a3);
            a0 = fma((float4)(x0.y), b1, a0); a1 = fma((float4)(x1.y), b1, a1); a2 = fma((float4)(x2.y), b1, a2); a3 = fma((float4)(x3.y), b1, a3);
            a0 = fma((float4)(x0.z), b2, a0); a1 = fma((float4)(x1.z), b2, a1); a2 = fma((float4)(x2.z), b2, a2); a3 = fma((float4)(x3.z), b2, a3);
            a0 = fma((float4)(x0.w), b3, a0); a1 = fma((float4)(x1.w), b3, a1); a2 = fma((float4)(x2.w), b3, a2); a3 = fma((float4)(x3.w), b3, a3);
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }

    if (n4 < N4) {
        if (apply_gelu) { a0 = fast_gelu_f4(a0); a1 = fast_gelu_f4(a1); a2 = fast_gelu_f4(a2); a3 = fast_gelu_f4(a3); }
        if (add_res) {
            if (m0 < M) Y[(y_row_off + m0) * N4 + n4] = a0 + res[(y_row_off + m0) * N4 + n4];
            if (m1 < M) Y[(y_row_off + m1) * N4 + n4] = a1 + res[(y_row_off + m1) * N4 + n4];
            if (m2 < M) Y[(y_row_off + m2) * N4 + n4] = a2 + res[(y_row_off + m2) * N4 + n4];
            if (m3 < M) Y[(y_row_off + m3) * N4 + n4] = a3 + res[(y_row_off + m3) * N4 + n4];
        } else {
            if (m0 < M) Y[(y_row_off + m0) * N4 + n4] = a0;
            if (m1 < M) Y[(y_row_off + m1) * N4 + n4] = a1;
            if (m2 < M) Y[(y_row_off + m2) * N4 + n4] = a2;
            if (m3 < M) Y[(y_row_off + m3) * N4 + n4] = a3;
        }
    }
}

__kernel void v3_win_attn_64_f4(
    __global const float4* qkv,
    __global const float* rel_bias,
    __global float4* out,
    const int nWh, const int nWw, const int h, const int ww, const int s)
{
    __local float4 Ks[64][4];
    __local float4 Vs[64][4];
    __local uchar reg_s[64];

    int tid = get_local_id(0);
    int w_global = get_group_id(0);
    int hd = get_group_id(1);

    int tok = w_global * 64 + tid;
    int qbase = tok * 36 + hd * 4;
    float4 q0 = qkv[qbase + 0], q1 = qkv[qbase + 1], q2 = qkv[qbase + 2], q3 = qkv[qbase + 3];

    int kbase = qbase + 12, vbase = qbase + 24;
    Ks[tid][0] = qkv[kbase + 0]; Ks[tid][1] = qkv[kbase + 1]; Ks[tid][2] = qkv[kbase + 2]; Ks[tid][3] = qkv[kbase + 3];
    Vs[tid][0] = qkv[vbase + 0]; Vs[tid][1] = qkv[vbase + 1]; Vs[tid][2] = qkv[vbase + 2]; Vs[tid][3] = qkv[vbase + 3];

    int need_mask = 0;
    if (s > 0) {
        int nW = nWh * nWw;
        int wid = w_global % nW;
        int wy = wid / nWw;
        int wx = wid - wy * nWw;
        if (wy == nWh - 1 || wx == nWw - 1) {
            need_mask = 1;
            int y = (wy << 3) + (tid >> 3);
            int x = (wx << 3) + (tid & 7);
            int ry = (y < h - 8) ? 0 : ((y < h - s) ? 1 : 2);
            int rx = (x < ww - 8) ? 0 : ((x < ww - s) ? 1 : 2);
            reg_s[tid] = (uchar)(ry * 3 + rx);
        }
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    float m = -1e30f, l = 0.0f;
    float4 o0 = (float4)(0.0f), o1 = (float4)(0.0f), o2 = (float4)(0.0f), o3 = (float4)(0.0f);
    uchar r_me = need_mask ? reg_s[tid] : 0;
    int b_off = (hd * 64 + tid) * 64;

    if (!need_mask) {
        for (int j = 0; j < 64; ++j) {
            float sc = (dot(q0, Ks[j][0]) + dot(q1, Ks[j][1]) + dot(q2, Ks[j][2]) + dot(q3, Ks[j][3])) * 0.25f
                       + rel_bias[b_off + j];
            float mn = fmax(m, sc);
            float a = native_exp(m - mn), p = native_exp(sc - mn);
            l = fma(l, a, p);
            o0 = fma(o0, (float4)(a), (float4)(p) * Vs[j][0]);
            o1 = fma(o1, (float4)(a), (float4)(p) * Vs[j][1]);
            o2 = fma(o2, (float4)(a), (float4)(p) * Vs[j][2]);
            o3 = fma(o3, (float4)(a), (float4)(p) * Vs[j][3]);
            m = mn;
        }
    } else {
        for (int j = 0; j < 64; ++j) {
            float sc = (dot(q0, Ks[j][0]) + dot(q1, Ks[j][1]) + dot(q2, Ks[j][2]) + dot(q3, Ks[j][3])) * 0.25f
                       + rel_bias[b_off + j];
            if (reg_s[j] != r_me) sc -= 100.0f;
            float mn = fmax(m, sc);
            float a = native_exp(m - mn), p = native_exp(sc - mn);
            l = fma(l, a, p);
            o0 = fma(o0, (float4)(a), (float4)(p) * Vs[j][0]);
            o1 = fma(o1, (float4)(a), (float4)(p) * Vs[j][1]);
            o2 = fma(o2, (float4)(a), (float4)(p) * Vs[j][2]);
            o3 = fma(o3, (float4)(a), (float4)(p) * Vs[j][3]);
            m = mn;
        }
    }
    float inv_l = native_recip(l);
    int obase = tok * 12 + hd * 4;
    out[obase + 0] = o0 * inv_l;
    out[obase + 1] = o1 * inv_l;
    out[obase + 2] = o2 * inv_l;
    out[obase + 3] = o3 * inv_l;
}

// Site-chunked 2x2 avg_pool + transpose + LayerNorm for sites [m0 .. m0+Mc-1]
__kernel void v3_pool2_transpose_ln_f4(
    __global const float4* x_nhwc,
    __global const float4* ln_w,
    __global const float4* ln_b,
    __global float4* xs_mnc,
    __global float4* tn_mnc,
    const int N, const int h, const int ww, const int m0, const int Mc)
{
    __local float s_sum[16][12];
    __local float s_var[16][12];
    int c4 = get_local_id(0);
    int ly = get_local_id(1);
    int wp = ww >> 1;
    int idx = get_group_id(0) * 16 + ly;
    int total = Mc * N;
    float4 val = (float4)(0.0f);
    if (idx < total) {
        int m_loc = idx / N;
        int n = idx - m_loc * N;
        int m = m0 + m_loc;
        int yp = m / wp;
        int xp = m - yp * wp;
        int y0 = yp << 1, x0 = xp << 1;
        int fbase = n * h * ww;
        float4 v00 = x_nhwc[(fbase + y0 * ww + x0) * 12 + c4];
        float4 v01 = x_nhwc[(fbase + y0 * ww + x0 + 1) * 12 + c4];
        float4 v10 = x_nhwc[(fbase + (y0 + 1) * ww + x0) * 12 + c4];
        float4 v11 = x_nhwc[(fbase + (y0 + 1) * ww + x0 + 1) * 12 + c4];
        val = 0.25f * (v00 + v01 + v10 + v11);
        xs_mnc[idx * 12 + c4] = val;
    }
    s_sum[ly][c4] = val.x + val.y + val.z + val.w;
    barrier(CLK_LOCAL_MEM_FENCE);
    float mean = 0.0f;
    for (int i = 0; i < 12; ++i) mean += s_sum[ly][i];
    mean *= (1.0f / 48.0f);
    float4 d = val - (float4)(mean);
    s_var[ly][c4] = dot(d, d);
    barrier(CLK_LOCAL_MEM_FENCE);
    float var = 0.0f;
    for (int i = 0; i < 12; ++i) var += s_var[ly][i];
    float inv = native_rsqrt(var * (1.0f / 48.0f) + 1e-5f);
    if (idx < total) {
        tn_mnc[idx * 12 + c4] = fma(d * inv, ln_w[c4], ln_b[c4]);
    }
}

__kernel void v3_inter_attn_f4(
    __global const float4* qkv,
    __global float4* out,
    const int Mc, const int N)
{
    int gid = get_global_id(0);
    int total = Mc * N * 3;
    if (gid >= total) return;
    int hd = gid % 3;
    int mn = gid / 3;
    int m = mn / N;

    int qbase = mn * 36 + hd * 4;
    float4 q0 = qkv[qbase + 0], q1 = qkv[qbase + 1], q2 = qkv[qbase + 2], q3 = qkv[qbase + 3];

    float mx = -1e30f, l = 0.0f;
    float4 o0 = (float4)(0.0f), o1 = (float4)(0.0f), o2 = (float4)(0.0f), o3 = (float4)(0.0f);
    int site_base = m * N * 36 + hd * 4;
    for (int kn = 0; kn < N; ++kn) {
        int kb = site_base + kn * 36 + 12;
        int vb = kb + 12;
        float sc = (dot(q0, qkv[kb + 0]) + dot(q1, qkv[kb + 1]) + dot(q2, qkv[kb + 2]) + dot(q3, qkv[kb + 3])) * 0.25f;
        float mn_new = fmax(mx, sc);
        float a = native_exp(mx - mn_new), p = native_exp(sc - mn_new);
        l = fma(l, a, p);
        o0 = fma(o0, (float4)(a), (float4)(p) * qkv[vb + 0]);
        o1 = fma(o1, (float4)(a), (float4)(p) * qkv[vb + 1]);
        o2 = fma(o2, (float4)(a), (float4)(p) * qkv[vb + 2]);
        o3 = fma(o3, (float4)(a), (float4)(p) * qkv[vb + 3]);
        mx = mn_new;
    }
    float inv_l = native_recip(l);
    int obase = mn * 12 + hd * 4;
    out[obase + 0] = o0 * inv_l;
    out[obase + 1] = o1 * inv_l;
    out[obase + 2] = o2 * inv_l;
    out[obase + 3] = o3 * inv_l;
}

__kernel void v3_sub_store_f4(
    __global const float4* t_mnc,
    __global const float4* xs_mnc,
    __global float4* delta_all,
    const int count4, const int dst_off4)
{
    int i = get_global_id(0);
    if (i < count4) delta_all[dst_off4 + i] = t_mnc[i] - xs_mnc[i];
}

__kernel void v3_inter_upsample_add_delta_f4(
    __global const float4* delta_mnc,
    __global float4* x_nhwc,
    const int N, const int h, const int ww)
{
    int gid = get_global_id(0);
    int total = N * h * ww * 12;
    if (gid >= total) return;
    int c4 = gid % 12;
    int tok = gid / 12;
    int x = tok % ww;
    int tmp = tok / ww;
    int y = tmp % h;
    int n = tmp / h;

    int hp = h >> 1, wp = ww >> 1;
    float sy = clamp(((float)y + 0.5f) * 0.5f - 0.5f, 0.0f, (float)(hp - 1));
    float sx = clamp(((float)x + 0.5f) * 0.5f - 0.5f, 0.0f, (float)(wp - 1));
    int iy0 = (int)sy, iy1 = min(iy0 + 1, hp - 1);
    int ix0 = (int)sx, ix1 = min(ix0 + 1, wp - 1);
    float fy = sy - (float)iy0, fx = sx - (float)ix0;

    int m00 = (iy0 * wp + ix0) * N + n;
    int m01 = (iy0 * wp + ix1) * N + n;
    int m10 = (iy1 * wp + ix0) * N + n;
    int m11 = (iy1 * wp + ix1) * N + n;

    float4 d00 = delta_mnc[m00 * 12 + c4];
    float4 d01 = delta_mnc[m01 * 12 + c4];
    float4 d10 = delta_mnc[m10 * 12 + c4];
    float4 d11 = delta_mnc[m11 * 12 + c4];

    float4 up = (1.0f - fy) * ((1.0f - fx) * d00 + fx * d01)
              + fy * ((1.0f - fx) * d10 + fx * d11);
    x_nhwc[gid] += up;
}

__kernel void v3_ps4_crop(
    __global const float* head_out,
    __global float* logits,
    const int Bc, const int H, const int Ww, const int h, const int w)
{
    int gid = get_global_id(0);
    int total = Bc * H * Ww;
    if (gid >= total) return;
    int x = gid % Ww;
    int t = gid / Ww;
    int y = t % H;
    int n = t / H;
    int ty = y >> 2, tx = x >> 2;
    int py = y & 3, px = x & 3;
    logits[gid] = head_out[((n * h + ty) * w + tx) * 16 + py * 4 + px];
}
)CL";

struct ClBuf {
    const OpenClLibrary* lib = nullptr;
    openfocus::gpu::cl::cl_mem mem = nullptr;
    size_t bytes = 0;
    ClBuf() = default;
    ClBuf(const ClBuf&) = delete;
    ClBuf& operator=(const ClBuf&) = delete;
    ClBuf(ClBuf&& o) noexcept : lib(o.lib), mem(o.mem), bytes(o.bytes) { o.mem = nullptr; o.bytes = 0; }
    ClBuf& operator=(ClBuf&& o) noexcept {
        if (this != &o) { reset(); lib = o.lib; mem = o.mem; bytes = o.bytes; o.mem = nullptr; o.bytes = 0; }
        return *this;
    }
    void reset() { if (mem && lib) lib->api().release_mem_object(mem); mem = nullptr; bytes = 0; }
    ~ClBuf() { reset(); }
};

struct IntraClW {
    ClBuf ln1_w, ln1_b, qkv_w, qkv_b, rel_bias, proj_w, proj_b, ln2_w, ln2_b, fc1_w, fc1_b, fc2_w, fc2_b;
};
struct InterClW {
    ClBuf ln1_w, ln1_b, qkv_w, qkv_b, proj_w, proj_b, ln2_w, ln2_b, fc1_w, fc1_b, fc2_w, fc2_b;
};
struct RoundClW {
    IntraClW intra_a, intra_b;
    InterClW inter_a, inter_b;
};

struct V3OpenClEngine {
    std::unique_ptr<OpenClContext> ctx;
    const OpenClLibrary* lib = nullptr;
    openfocus::gpu::cl::cl_command_queue q = nullptr;
    std::unordered_map<std::string, openfocus::gpu::cl::cl_kernel> K;
    FileKey loaded_key;

    ClBuf stem_w, stem_b, stem_ln_w, stem_ln_b;
    RoundClW u4a, u4b;
    ClBuf head_ln_w, head_ln_b, head_w, head_b;

    struct Workspace {
        ClBuf w_in, w_out, w_x, w_delta, w_win, w_qkv, w_attn, w_hid, w_xs, w_tn, w_t, w_head;
        size_t cap_in = 0, cap_x_tok = 0, cap_delta_tok = 0, cap_chunk_tok = 0, cap_inter_tok = 0;
    } ws;

    ClBuf upload(const float* p, size_t n) {
        using namespace openfocus::gpu::cl;
        cl_int err = kSuccess;
        size_t bytes = std::max<size_t>(16, n * sizeof(float));
        cl_mem m = lib->api().create_buffer(ctx->context(), kMemReadOnly | kMemCopyHostPtr,
                                            bytes, const_cast<float*>(p), &err);
        if (err != kSuccess || !m) throw std::runtime_error("OpenCL V3 create_buffer ro failed");
        ClBuf b; b.lib = lib; b.mem = m; b.bytes = bytes;
        return b;
    }
    ClBuf upload(const TensorF32& t) { return upload(t.data.data(), t.data.size()); }

    ClBuf alloc_rw(size_t n_floats) {
        using namespace openfocus::gpu::cl;
        cl_int err = kSuccess;
        size_t bytes = std::max<size_t>(16, n_floats * sizeof(float));
        cl_mem m = lib->api().create_buffer(ctx->context(), kMemReadWrite, bytes, nullptr, &err);
        if (err != kSuccess || !m) throw std::runtime_error("OpenCL V3 create_buffer rw failed");
        ClBuf b; b.lib = lib; b.mem = m; b.bytes = bytes;
        return b;
    }

    template <typename T>
    void arg(openfocus::gpu::cl::cl_kernel k, openfocus::gpu::cl::cl_uint idx, const T& v) {
        if (lib->api().set_kernel_arg(k, idx, sizeof(T), &v) != openfocus::gpu::cl::kSuccess)
            throw std::runtime_error("OpenCL V3 set_kernel_arg failed");
    }

    void init_context() {
        if (ctx && ctx->is_valid()) return;
        std::string err;
        ctx = OpenClContext::create_default(&err, false);
        if (!ctx || !ctx->is_valid()) throw std::runtime_error("OpenCL init failed: " + err);
        lib = ctx->library();
        q = ctx->queue();
        const std::string opts = "-cl-mad-enable -cl-no-signed-zeros -cl-fast-relaxed-math";
        std::string log;
        openfocus::gpu::cl::cl_program prog = nullptr;
        if (!ctx->program_cache().get_or_build(kV3ClSource, opts, prog, &log)) {
            throw std::runtime_error("OpenCL V3 program build failed: " + log);
        }
        for (const char* name : {
                 "v3_stem_ln_f4", "v3_ln48_f4", "v3_ln_roll_win_f4", "v3_unwin_res_ln2_f4",
                 "v3_gemm_f4", "v3_win_attn_64_f4", "v3_pool2_transpose_ln_f4",
                 "v3_inter_attn_f4", "v3_sub_store_f4", "v3_inter_upsample_add_delta_f4", "v3_ps4_crop"}) {
            openfocus::gpu::cl::cl_kernel kern = nullptr;
            if (!ctx->program_cache().get_kernel(kV3ClSource, opts, name, kern, &log)) {
                throw std::runtime_error(std::string("OpenCL V3 kernel missing: ") + name);
            }
            K[name] = kern;
        }
    }

    void ensure_weights(const std::string& onnx_path) {
        init_context();
        FileKey key = make_file_key(onnx_path);
        if (key == loaded_key && stem_w.mem != nullptr) return;
        auto inits = openfocus::onnx_mini::load_onnx_f32_initializers_seq(onnx_path);
        validate_v3_initializers(inits);

        std::vector<float> sw(16 * 48);
        for (int co = 0; co < 48; ++co)
            for (int k = 0; k < 16; ++k)
                sw[k * 48 + co] = inits[0].data[co * 16 + k];
        stem_w = upload(sw.data(), sw.size());
        stem_b = upload(inits[1]);
        stem_ln_w = upload(inits[2]);
        stem_ln_b = upload(inits[3]);

        auto load_intra = [&](IntraClW& dst, int b_base, int w_base) {
            dst.ln1_w = upload(inits[b_base + 0]); dst.ln1_b = upload(inits[b_base + 1]);
            dst.qkv_b = upload(inits[b_base + 2]); dst.proj_b = upload(inits[b_base + 3]);
            dst.ln2_w = upload(inits[b_base + 4]); dst.ln2_b = upload(inits[b_base + 5]);
            dst.fc1_b = upload(inits[b_base + 6]); dst.fc2_b = upload(inits[b_base + 7]);
            dst.qkv_w = upload(inits[w_base + 0]);
            dst.rel_bias = upload(inits[w_base + 1]);
            dst.proj_w = upload(inits[w_base + 2]);
            dst.fc1_w = upload(inits[w_base + 3]);
            dst.fc2_w = upload(inits[w_base + 4]);
        };
        auto load_inter = [&](InterClW& dst, int b_base, int w_base) {
            dst.ln1_w = upload(inits[b_base + 0]); dst.ln1_b = upload(inits[b_base + 1]);
            dst.qkv_b = upload(inits[b_base + 2]); dst.proj_b = upload(inits[b_base + 3]);
            dst.ln2_w = upload(inits[b_base + 4]); dst.ln2_b = upload(inits[b_base + 5]);
            dst.fc1_b = upload(inits[b_base + 6]); dst.fc2_b = upload(inits[b_base + 7]);
            dst.qkv_w = upload(inits[w_base + 0]);
            dst.proj_w = upload(inits[w_base + 1]);
            dst.fc1_w = upload(inits[w_base + 2]);
            dst.fc2_w = upload(inits[w_base + 3]);
        };

        load_intra(u4a.intra_a, 4, 71);  load_inter(u4a.inter_a, 20, 76);
        load_intra(u4a.intra_b, 12, 80); load_inter(u4a.inter_b, 28, 85);
        load_intra(u4b.intra_a, 36, 89); load_inter(u4b.inter_a, 52, 94);
        load_intra(u4b.intra_b, 44, 98); load_inter(u4b.inter_b, 60, 103);

        head_ln_w = upload(inits[68]); head_ln_b = upload(inits[69]);
        head_b = upload(inits[70]); head_w = upload(inits[107]);
        loaded_key = key;
    }

    void run1d(openfocus::gpu::cl::cl_kernel k, size_t n, size_t lsz = 128) {
        size_t g = ((n + lsz - 1) / lsz) * lsz;
        auto err = lib->api().enqueue_nd_range_kernel(q, k, 1, nullptr, &g, &lsz, 0, nullptr, nullptr);
        if (err != openfocus::gpu::cl::kSuccess)
            throw std::runtime_error("OpenCL V3 run1d failed: " + std::to_string(err));
    }
    void run_ln_grid(openfocus::gpu::cl::cl_kernel k, int tokens) {
        size_t l[2] = {12, 16};
        size_t g[2] = {((size_t)(tokens + 15) / 16) * 12, 16};
        auto err = lib->api().enqueue_nd_range_kernel(q, k, 2, nullptr, g, l, 0, nullptr, nullptr);
        if (err != openfocus::gpu::cl::kSuccess)
            throw std::runtime_error("OpenCL V3 run_ln_grid failed: " + std::to_string(err));
    }
    void gemm(openfocus::gpu::cl::cl_mem X, const ClBuf& W, const ClBuf& B,
              openfocus::gpu::cl::cl_mem res, openfocus::gpu::cl::cl_mem Y,
              int M, int K_dim, int N_dim, int gelu, int add_res, int y_row_off = 0) {
        auto k = K["v3_gemm_f4"];
        int K4 = K_dim / 4, N4 = N_dim / 4;
        arg(k, 0, X); arg(k, 1, W.mem); arg(k, 2, B.mem); arg(k, 3, res); arg(k, 4, Y);
        arg(k, 5, M); arg(k, 6, K4); arg(k, 7, N4); arg(k, 8, gelu); arg(k, 9, add_res); arg(k, 10, y_row_off);
        size_t l[2] = {12, 16};
        size_t g[2] = {((size_t)(M + 63) / 64) * 12, ((size_t)(N4 + 11) / 12) * 16};
        auto err = lib->api().enqueue_nd_range_kernel(q, k, 2, nullptr, g, l, 0, nullptr, nullptr);
        if (err != openfocus::gpu::cl::kSuccess)
            throw std::runtime_error("OpenCL V3 gemm failed: " + std::to_string(err));
    }

    void ensure_ws(size_t chunk_in, size_t total_x_tok, size_t total_delta_tok,
                   size_t chunk_tok, size_t inter_tok) {
        if (chunk_in > ws.cap_in) {
            ws.w_in = alloc_rw(chunk_in);
            ws.w_out = alloc_rw(chunk_in);
            ws.cap_in = chunk_in;
        }
        if (total_x_tok > ws.cap_x_tok) {
            ws.w_x = alloc_rw(total_x_tok * 48);
            ws.cap_x_tok = total_x_tok;
        }
        if (total_delta_tok > ws.cap_delta_tok) {
            ws.w_delta = alloc_rw(total_delta_tok * 48);
            ws.cap_delta_tok = total_delta_tok;
        }
        size_t work_tok = std::max(chunk_tok, inter_tok);
        if (work_tok > ws.cap_chunk_tok) {
            ws.w_win = alloc_rw(work_tok * 48);
            ws.w_qkv = alloc_rw(work_tok * 144);
            ws.w_attn = alloc_rw(work_tok * 48);
            ws.w_hid = alloc_rw(work_tok * 96);
            ws.w_head = alloc_rw(chunk_tok * 16);
            ws.cap_chunk_tok = work_tok;
        } else if (chunk_tok * 16 * sizeof(float) > ws.w_head.bytes) {
            ws.w_head = alloc_rw(chunk_tok * 16);
        }
        if (inter_tok > ws.cap_inter_tok) {
            ws.w_xs = alloc_rw(inter_tok * 48);
            ws.w_tn = alloc_rw(inter_tok * 48);
            ws.w_t = alloc_rw(inter_tok * 48);
            ws.cap_inter_tok = inter_tok;
        }
    }

    void run_intra_chunked(const IntraClW& w, int N, int h, int ww, int shift, int BcMax) {
        int s = (shift > 0 && std::min(h, ww) > 8) ? shift : 0;
        int nWh = h / 8, nWw = ww / 8;
        int hw = h * ww;
        for (int n0 = 0; n0 < N; n0 += BcMax) {
            int bc = std::min(BcMax, N - n0);
            int tok_off = n0 * hw;
            int chunk_tok = bc * hw;
            {
                auto k = K["v3_ln_roll_win_f4"];
                arg(k, 0, ws.w_x.mem); arg(k, 1, w.ln1_w.mem); arg(k, 2, w.ln1_b.mem); arg(k, 3, ws.w_win.mem);
                arg(k, 4, bc); arg(k, 5, h); arg(k, 6, ww); arg(k, 7, s); arg(k, 8, tok_off);
                run_ln_grid(k, chunk_tok);
            }
            gemm(ws.w_win.mem, w.qkv_w, w.qkv_b, ws.w_win.mem, ws.w_qkv.mem, chunk_tok, 48, 144, 0, 0, 0);
            {
                auto k = K["v3_win_attn_64_f4"];
                arg(k, 0, ws.w_qkv.mem); arg(k, 1, w.rel_bias.mem); arg(k, 2, ws.w_attn.mem);
                arg(k, 3, nWh); arg(k, 4, nWw); arg(k, 5, h); arg(k, 6, ww); arg(k, 7, s);
                size_t l[2] = {64, 1};
                size_t g[2] = {(size_t)bc * nWh * nWw * 64, 3};
                if (lib->api().enqueue_nd_range_kernel(q, k, 2, nullptr, g, l, 0, nullptr, nullptr) != openfocus::gpu::cl::kSuccess)
                    throw std::runtime_error("OpenCL V3 win_attn failed");
            }
            gemm(ws.w_attn.mem, w.proj_w, w.proj_b, ws.w_attn.mem, ws.w_win.mem, chunk_tok, 48, 48, 0, 0, 0);
            {
                auto k = K["v3_unwin_res_ln2_f4"];
                arg(k, 0, ws.w_win.mem); arg(k, 1, ws.w_x.mem); arg(k, 2, w.ln2_w.mem); arg(k, 3, w.ln2_b.mem);
                arg(k, 4, ws.w_attn.mem); arg(k, 5, bc); arg(k, 6, h); arg(k, 7, ww); arg(k, 8, s); arg(k, 9, tok_off);
                run_ln_grid(k, chunk_tok);
            }
            gemm(ws.w_attn.mem, w.fc1_w, w.fc1_b, ws.w_attn.mem, ws.w_hid.mem, chunk_tok, 48, 96, 1, 0, 0);
            gemm(ws.w_hid.mem, w.fc2_w, w.fc2_b, ws.w_x.mem, ws.w_x.mem, chunk_tok, 96, 48, 0, 1, tok_off);
        }
    }

    void run_inter_chunked(const InterClW& w, int N, int h, int ww, int McMax) {
        int hp = h / 2, wp = ww / 2;
        int M = hp * wp;
        for (int m0 = 0; m0 < M; m0 += McMax) {
            int mc = std::min(McMax, M - m0);
            int MN = mc * N;
            {
                auto k = K["v3_pool2_transpose_ln_f4"];
                arg(k, 0, ws.w_x.mem); arg(k, 1, w.ln1_w.mem); arg(k, 2, w.ln1_b.mem);
                arg(k, 3, ws.w_xs.mem); arg(k, 4, ws.w_tn.mem);
                arg(k, 5, N); arg(k, 6, h); arg(k, 7, ww); arg(k, 8, m0); arg(k, 9, mc);
                run_ln_grid(k, MN);
            }
            gemm(ws.w_tn.mem, w.qkv_w, w.qkv_b, ws.w_tn.mem, ws.w_qkv.mem, MN, 48, 144, 0, 0, 0);
            {
                auto k = K["v3_inter_attn_f4"];
                arg(k, 0, ws.w_qkv.mem); arg(k, 1, ws.w_attn.mem); arg(k, 2, mc); arg(k, 3, N);
                run1d(k, (size_t)MN * 3, 128);
            }
            gemm(ws.w_attn.mem, w.proj_w, w.proj_b, ws.w_xs.mem, ws.w_t.mem, MN, 48, 48, 0, 1, 0);
            {
                auto k = K["v3_ln48_f4"];
                int zero = 0;
                arg(k, 0, ws.w_t.mem); arg(k, 1, w.ln2_w.mem); arg(k, 2, w.ln2_b.mem);
                arg(k, 3, ws.w_tn.mem); arg(k, 4, MN); arg(k, 5, zero);
                run_ln_grid(k, MN);
            }
            gemm(ws.w_tn.mem, w.fc1_w, w.fc1_b, ws.w_tn.mem, ws.w_hid.mem, MN, 48, 96, 1, 0, 0);
            gemm(ws.w_hid.mem, w.fc2_w, w.fc2_b, ws.w_t.mem, ws.w_t.mem, MN, 96, 48, 0, 1, 0);
            {
                auto k = K["v3_sub_store_f4"];
                int count4 = MN * 12;
                int dst_off4 = m0 * N * 12;
                arg(k, 0, ws.w_t.mem); arg(k, 1, ws.w_xs.mem); arg(k, 2, ws.w_delta.mem);
                arg(k, 3, count4); arg(k, 4, dst_off4);
                run1d(k, (size_t)count4, 256);
            }
        }
        {
            auto k = K["v3_inter_upsample_add_delta_f4"];
            arg(k, 0, ws.w_delta.mem); arg(k, 1, ws.w_x.mem);
            arg(k, 2, N); arg(k, 3, h); arg(k, 4, ww);
            run1d(k, (size_t)N * h * ww * 12, 192);
        }
    }

    void run_logits(const float* in_nhw, int N, int H, int Ww, float* out_nhw) {
        int ph = (64 - (H % 64)) % 64;
        int pw = (64 - (Ww % 64)) % 64;
        int Hp = H + ph, Wp = Ww + pw;
        int h = Hp / 4, w = Wp / 4;
        int reflect_pad = (ph < H && pw < Ww) ? 1 : 0;
        size_t hw = (size_t)h * w;
        size_t np1 = (size_t)H * Ww;

        // Bound temporary intra/inter buffers to ~192 MB max (keeps huge stacks in bounded VRAM!)
        size_t max_work_tok = 262144; // 262K tokens -> ~350 MB total across qkv+hid+win+attn
        int BcMax = (int)std::max<size_t>(1, std::min<size_t>((size_t)N, std::max<size_t>(1, max_work_tok / hw)));
        size_t M = (size_t)(h / 2) * (size_t)(w / 2);
        int McMax = (int)std::max<size_t>(1, std::min<size_t>(M, std::max<size_t>(1, max_work_tok / (size_t)N)));

        ensure_ws((size_t)BcMax * np1, (size_t)N * hw, M * (size_t)N,
                  (size_t)BcMax * hw, (size_t)McMax * (size_t)N);

        // Stem (chunked by BcMax layers)
        for (int n0 = 0; n0 < N; n0 += BcMax) {
            int bc = std::min(BcMax, N - n0);
            ctx->write_buffer(ws.w_in.mem, in_nhw + (size_t)n0 * np1, (size_t)bc * np1 * sizeof(float), 0, false);
            auto k = K["v3_stem_ln_f4"];
            int out_off = n0 * (int)hw;
            arg(k, 0, ws.w_in.mem); arg(k, 1, stem_w.mem); arg(k, 2, stem_b.mem);
            arg(k, 3, stem_ln_w.mem); arg(k, 4, stem_ln_b.mem); arg(k, 5, ws.w_x.mem);
            arg(k, 6, bc); arg(k, 7, H); arg(k, 8, Ww); arg(k, 9, h); arg(k, 10, w);
            arg(k, 11, reflect_pad); arg(k, 12, out_off);
            run_ln_grid(k, bc * (int)hw);
        }

        auto run_round = [&](const RoundClW& r) {
            run_intra_chunked(r.intra_a, N, h, w, 0, BcMax);
            run_inter_chunked(r.inter_a, N, h, w, McMax);
            run_intra_chunked(r.intra_b, N, h, w, 4, BcMax);
            run_inter_chunked(r.inter_b, N, h, w, McMax);
        };
        run_round(u4a);
        run_round(u4b);

        // Head + readback (chunked by BcMax layers)
        for (int n0 = 0; n0 < N; n0 += BcMax) {
            int bc = std::min(BcMax, N - n0);
            int tok_off = n0 * (int)hw;
            int c_tok = bc * (int)hw;
            {
                auto k = K["v3_ln48_f4"];
                arg(k, 0, ws.w_x.mem); arg(k, 1, head_ln_w.mem); arg(k, 2, head_ln_b.mem);
                arg(k, 3, ws.w_win.mem); arg(k, 4, c_tok); arg(k, 5, tok_off);
                run_ln_grid(k, c_tok);
            }
            gemm(ws.w_win.mem, head_w, head_b, ws.w_win.mem, ws.w_head.mem, c_tok, 48, 16, 0, 0, 0);
            {
                auto k = K["v3_ps4_crop"];
                arg(k, 0, ws.w_head.mem); arg(k, 1, ws.w_out.mem);
                arg(k, 2, bc); arg(k, 3, H); arg(k, 4, Ww); arg(k, 5, h); arg(k, 6, w);
                run1d(k, (size_t)bc * np1, 256);
            }
            ctx->read_buffer(ws.w_out.mem, out_nhw + (size_t)n0 * np1, (size_t)bc * np1 * sizeof(float), 0, true);
        }
        ctx->finish();
    }

    void release_workspace() { ws = Workspace{}; }
};

// ============================================================================
// Portable Multi-Threaded C++17 CPU Backend for StackMFF V1 / V2 / V3
// ============================================================================

inline float cpu_gelu(float x) {
    return 0.5f * x * (1.0f + std::erff(x * 0.7071067811865475244f));
}

struct IntraCpuW {
    std::vector<float> ln1_w, ln1_b, qkv_w, qkv_b, rel_bias, proj_w, proj_b, ln2_w, ln2_b, fc1_w, fc1_b, fc2_w, fc2_b;
};
struct InterCpuW {
    std::vector<float> ln1_w, ln1_b, qkv_w, qkv_b, proj_w, proj_b, ln2_w, ln2_b, fc1_w, fc1_b, fc2_w, fc2_b;
};
struct RoundCpuW {
    IntraCpuW intra_a, intra_b;
    InterCpuW inter_a, inter_b;
};
struct V3CpuWeights {
    FileKey key;
    std::vector<float> stem_w, stem_b, stem_ln_w, stem_ln_b;
    RoundCpuW u4a, u4b;
    std::vector<float> head_ln_w, head_ln_b, head_w, head_b;
};

V3CpuWeights load_v3_cpu_weights(const std::string& onnx_path) {
    auto inits = openfocus::onnx_mini::load_onnx_f32_initializers_seq(onnx_path);
    validate_v3_initializers(inits);
    V3CpuWeights w;
    w.key = make_file_key(onnx_path);
    w.stem_w.resize(16 * 48);
    for (int co = 0; co < 48; ++co)
        for (int k = 0; k < 16; ++k)
            w.stem_w[k * 48 + co] = inits[0].data[co * 16 + k];
    w.stem_b = inits[1].data; w.stem_ln_w = inits[2].data; w.stem_ln_b = inits[3].data;

    auto load_intra = [&](IntraCpuW& dst, int b_base, int w_base) {
        dst.ln1_w = inits[b_base + 0].data; dst.ln1_b = inits[b_base + 1].data;
        dst.qkv_b = inits[b_base + 2].data; dst.proj_b = inits[b_base + 3].data;
        dst.ln2_w = inits[b_base + 4].data; dst.ln2_b = inits[b_base + 5].data;
        dst.fc1_b = inits[b_base + 6].data; dst.fc2_b = inits[b_base + 7].data;
        dst.qkv_w = inits[w_base + 0].data; dst.rel_bias = inits[w_base + 1].data;
        dst.proj_w = inits[w_base + 2].data; dst.fc1_w = inits[w_base + 3].data;
        dst.fc2_w = inits[w_base + 4].data;
    };
    auto load_inter = [&](InterCpuW& dst, int b_base, int w_base) {
        dst.ln1_w = inits[b_base + 0].data; dst.ln1_b = inits[b_base + 1].data;
        dst.qkv_b = inits[b_base + 2].data; dst.proj_b = inits[b_base + 3].data;
        dst.ln2_w = inits[b_base + 4].data; dst.ln2_b = inits[b_base + 5].data;
        dst.fc1_b = inits[b_base + 6].data; dst.fc2_b = inits[b_base + 7].data;
        dst.qkv_w = inits[w_base + 0].data; dst.proj_w = inits[w_base + 1].data;
        dst.fc1_w = inits[w_base + 2].data; dst.fc2_w = inits[w_base + 3].data;
    };
    load_intra(w.u4a.intra_a, 4, 71);  load_inter(w.u4a.inter_a, 20, 76);
    load_intra(w.u4a.intra_b, 12, 80); load_inter(w.u4a.inter_b, 28, 85);
    load_intra(w.u4b.intra_a, 36, 89); load_inter(w.u4b.inter_a, 52, 94);
    load_intra(w.u4b.intra_b, 44, 98); load_inter(w.u4b.inter_b, 60, 103);
    w.head_ln_w = inits[68].data; w.head_ln_b = inits[69].data;
    w.head_b = inits[70].data; w.head_w = inits[107].data;
    return w;
}

void v3_cpu_ln48(const float* x, const float* w, const float* b, float* y) {
    float s = 0.0f;
    for (int c = 0; c < 48; ++c) s += x[c];
    float m = s * (1.0f / 48.0f);
    float vs = 0.0f;
    for (int c = 0; c < 48; ++c) { float d = x[c] - m; vs += d * d; }
    float inv = 1.0f / std::sqrt(vs * (1.0f / 48.0f) + 1e-5f);
    for (int c = 0; c < 48; ++c) y[c] = (x[c] - m) * inv * w[c] + b[c];
}

void v3_cpu_linear(const float* x, const float* W, const float* B, float* y, int K, int N, bool gelu) {
    std::memcpy(y, B, (size_t)N * sizeof(float));
    for (int k = 0; k < K; ++k) {
        float xv = x[k];
        const float* wr = W + (size_t)k * N;
        for (int j = 0; j < N; ++j) y[j] += xv * wr[j];
    }
    if (gelu) for (int j = 0; j < N; ++j) y[j] = cpu_gelu(y[j]);
}

void run_v3_cpu(const V3CpuWeights& w, const float* in_nhw, int N, int H, int Ww,
                int num_threads, float* out_nhw) {
    const int ph = (64 - (H % 64)) % 64;
    const int pw = (64 - (Ww % 64)) % 64;
    const int Hp = H + ph, Wp = Ww + pw;
    const int h = Hp / 4, ww = Wp / 4;
    const int hw = h * ww;
    const bool reflect_pad = (ph < H && pw < Ww);
    const size_t np1 = (size_t)H * Ww;

    std::vector<float> X((size_t)N * hw * 48);

    // Stem + LN
    openfocus::parallel_bands(N, 1, num_threads, [&](int64_t n0, int64_t n1) {
        float tmp[48];
        for (int n = (int)n0; n < (int)n1; ++n) {
            const float* img = in_nhw + (size_t)n * np1;
            for (int y = 0; y < h; ++y) {
                for (int x = 0; x < ww; ++x) {
                    std::memcpy(tmp, w.stem_b.data(), 48 * sizeof(float));
                    for (int ky = 0; ky < 4; ++ky) {
                        int iy = y * 4 + ky;
                        if (iy >= H) iy = reflect_pad ? (2 * H - 2 - iy) : (H - 1);
                        const float* row = img + (size_t)iy * Ww;
                        for (int kx = 0; kx < 4; ++kx) {
                            int ix = x * 4 + kx;
                            if (ix >= Ww) ix = reflect_pad ? (2 * Ww - 2 - ix) : (Ww - 1);
                            float px = row[ix];
                            const float* wr = w.stem_w.data() + (ky * 4 + kx) * 48;
                            for (int c = 0; c < 48; ++c) tmp[c] += px * wr[c];
                        }
                    }
                    v3_cpu_ln48(tmp, w.stem_ln_w.data(), w.stem_ln_b.data(),
                                X.data() + ((size_t)n * hw + y * ww + x) * 48);
                }
            }
        }
    });

    auto run_intra = [&](const IntraCpuW& iw, int shift) {
        const int s = (shift > 0 && std::min(h, ww) > 8) ? shift : 0;
        const int nWh = h / 8, nWw = ww / 8;
        openfocus::parallel_bands(N, 1, num_threads, [&](int64_t n0, int64_t n1) {
            std::vector<float> qkv(64 * 144), att(64 * 48);
            float tok_ln[48], proj_o[48], hid[96], mlp_o[48];
            uint8_t reg[64];
            for (int n = (int)n0; n < (int)n1; ++n) {
                float* xn = X.data() + (size_t)n * hw * 48;
                std::vector<float> out_n((size_t)hw * 48);
                for (int wy = 0; wy < nWh; ++wy) {
                    for (int wx = 0; wx < nWw; ++wx) {
                        bool need_mask = (s > 0) && (wy == nWh - 1 || wx == nWw - 1);
                        for (int t = 0; t < 64; ++t) {
                            int ry = wy * 8 + (t >> 3), rx = wx * 8 + (t & 7);
                            int sy = (ry + s) % h, sx = (rx + s) % ww;
                            v3_cpu_ln48(xn + (sy * ww + sx) * 48, iw.ln1_w.data(), iw.ln1_b.data(), tok_ln);
                            v3_cpu_linear(tok_ln, iw.qkv_w.data(), iw.qkv_b.data(), qkv.data() + t * 144, 48, 144, false);
                            if (need_mask) {
                                int rry = (ry < h - 8) ? 0 : ((ry < h - s) ? 1 : 2);
                                int rrx = (rx < ww - 8) ? 0 : ((rx < ww - s) ? 1 : 2);
                                reg[t] = (uint8_t)(rry * 3 + rrx);
                            }
                        }
                        for (int hd = 0; hd < 3; ++hd) {
                            for (int i = 0; i < 64; ++i) {
                                const float* qi = qkv.data() + i * 144 + hd * 16;
                                const float* rb = iw.rel_bias.data() + (hd * 64 + i) * 64;
                                float sc[64], mx = -1e30f;
                                for (int j = 0; j < 64; ++j) {
                                    const float* kj = qkv.data() + j * 144 + 48 + hd * 16;
                                    float d = 0.0f;
                                    for (int k = 0; k < 16; ++k) d += qi[k] * kj[k];
                                    float v = d * 0.25f + rb[j];
                                    if (need_mask && reg[j] != reg[i]) v -= 100.0f;
                                    sc[j] = v;
                                    if (v > mx) mx = v;
                                }
                                float sm = 0.0f;
                                for (int j = 0; j < 64; ++j) { sc[j] = std::exp(sc[j] - mx); sm += sc[j]; }
                                float inv = 1.0f / sm;
                                float* oi = att.data() + i * 48 + hd * 16;
                                std::memset(oi, 0, 16 * sizeof(float));
                                for (int j = 0; j < 64; ++j) {
                                    float p = sc[j] * inv;
                                    const float* vj = qkv.data() + j * 144 + 96 + hd * 16;
                                    for (int k = 0; k < 16; ++k) oi[k] += p * vj[k];
                                }
                            }
                        }
                        for (int t = 0; t < 64; ++t) {
                            int ry = wy * 8 + (t >> 3), rx = wx * 8 + (t & 7);
                            int sy = (ry + s) % h, sx = (rx + s) % ww;
                            v3_cpu_linear(att.data() + t * 48, iw.proj_w.data(), iw.proj_b.data(), proj_o, 48, 48, false);
                            float* dst = out_n.data() + (sy * ww + sx) * 48;
                            const float* src = xn + (sy * ww + sx) * 48;
                            for (int c = 0; c < 48; ++c) dst[c] = src[c] + proj_o[c];
                        }
                    }
                }
                for (int p = 0; p < hw; ++p) {
                    float* dst = out_n.data() + (size_t)p * 48;
                    v3_cpu_ln48(dst, iw.ln2_w.data(), iw.ln2_b.data(), tok_ln);
                    v3_cpu_linear(tok_ln, iw.fc1_w.data(), iw.fc1_b.data(), hid, 48, 96, true);
                    v3_cpu_linear(hid, iw.fc2_w.data(), iw.fc2_b.data(), mlp_o, 96, 48, false);
                    for (int c = 0; c < 48; ++c) xn[(size_t)p * 48 + c] = dst[c] + mlp_o[c];
                }
            }
        });
    };

    auto run_inter = [&](const InterCpuW& iw) {
        const int hp = h / 2, wp = ww / 2, M = hp * wp;
        std::vector<float> delta((size_t)M * N * 48);
        openfocus::parallel_bands(M, 16, num_threads, [&](int64_t m0, int64_t m1) {
            std::vector<float> xs((size_t)N * 48), qkv((size_t)N * 144), att((size_t)N * 48), tcur((size_t)N * 48);
            float tok_ln[48], proj_o[48], hid[96], mlp_o[48];
            for (int m = (int)m0; m < (int)m1; ++m) {
                int yp = m / wp, xp = m % wp;
                int y0 = yp * 2, x0 = xp * 2;
                for (int n = 0; n < N; ++n) {
                    const float* xn = X.data() + (size_t)n * hw * 48;
                    const float* p00 = xn + (y0 * ww + x0) * 48;
                    const float* p01 = xn + (y0 * ww + x0 + 1) * 48;
                    const float* p10 = xn + ((y0 + 1) * ww + x0) * 48;
                    const float* p11 = xn + ((y0 + 1) * ww + x0 + 1) * 48;
                    float* xd = xs.data() + (size_t)n * 48;
                    for (int c = 0; c < 48; ++c) xd[c] = 0.25f * (p00[c] + p01[c] + p10[c] + p11[c]);
                    v3_cpu_ln48(xd, iw.ln1_w.data(), iw.ln1_b.data(), tok_ln);
                    v3_cpu_linear(tok_ln, iw.qkv_w.data(), iw.qkv_b.data(), qkv.data() + (size_t)n * 144, 48, 144, false);
                }
                for (int hd = 0; hd < 3; ++hd) {
                    for (int qn = 0; qn < N; ++qn) {
                        const float* q = qkv.data() + (size_t)qn * 144 + hd * 16;
                        float mx = -1e30f, l = 0.0f;
                        float o[16] = {};
                        for (int kn = 0; kn < N; ++kn) {
                            const float* k = qkv.data() + (size_t)kn * 144 + 48 + hd * 16;
                            const float* v = qkv.data() + (size_t)kn * 144 + 96 + hd * 16;
                            float d = 0.0f;
                            for (int i = 0; i < 16; ++i) d += q[i] * k[i];
                            float sc = d * 0.25f;
                            float mn = std::max(mx, sc);
                            float a = std::exp(mx - mn), p = std::exp(sc - mn);
                            l = l * a + p;
                            for (int i = 0; i < 16; ++i) o[i] = o[i] * a + p * v[i];
                            mx = mn;
                        }
                        float inv = 1.0f / l;
                        float* dst = att.data() + (size_t)qn * 48 + hd * 16;
                        for (int i = 0; i < 16; ++i) dst[i] = o[i] * inv;
                    }
                }
                for (int n = 0; n < N; ++n) {
                    v3_cpu_linear(att.data() + (size_t)n * 48, iw.proj_w.data(), iw.proj_b.data(), proj_o, 48, 48, false);
                    float* tc = tcur.data() + (size_t)n * 48;
                    const float* x0s = xs.data() + (size_t)n * 48;
                    for (int c = 0; c < 48; ++c) tc[c] = x0s[c] + proj_o[c];
                    v3_cpu_ln48(tc, iw.ln2_w.data(), iw.ln2_b.data(), tok_ln);
                    v3_cpu_linear(tok_ln, iw.fc1_w.data(), iw.fc1_b.data(), hid, 48, 96, true);
                    v3_cpu_linear(hid, iw.fc2_w.data(), iw.fc2_b.data(), mlp_o, 96, 48, false);
                    float* dm = delta.data() + ((size_t)m * N + n) * 48;
                    for (int c = 0; c < 48; ++c) dm[c] = (tc[c] + mlp_o[c]) - x0s[c];
                }
            }
        });
        openfocus::parallel_bands(N, 1, num_threads, [&](int64_t n0, int64_t n1) {
            for (int n = (int)n0; n < (int)n1; ++n) {
                float* xn = X.data() + (size_t)n * hw * 48;
                for (int y = 0; y < h; ++y) {
                    float sy = std::clamp(((float)y + 0.5f) * 0.5f - 0.5f, 0.0f, (float)(hp - 1));
                    int iy0 = (int)sy, iy1 = std::min(iy0 + 1, hp - 1);
                    float fy = sy - (float)iy0;
                    for (int x = 0; x < ww; ++x) {
                        float sx = std::clamp(((float)x + 0.5f) * 0.5f - 0.5f, 0.0f, (float)(wp - 1));
                        int ix0 = (int)sx, ix1 = std::min(ix0 + 1, wp - 1);
                        float fx = sx - (float)ix0;
                        float w00 = (1.0f - fy) * (1.0f - fx), w01 = (1.0f - fy) * fx;
                        float w10 = fy * (1.0f - fx), w11 = fy * fx;
                        const float* d00 = delta.data() + (((size_t)iy0 * wp + ix0) * N + n) * 48;
                        const float* d01 = delta.data() + (((size_t)iy0 * wp + ix1) * N + n) * 48;
                        const float* d10 = delta.data() + (((size_t)iy1 * wp + ix0) * N + n) * 48;
                        const float* d11 = delta.data() + (((size_t)iy1 * wp + ix1) * N + n) * 48;
                        float* dst = xn + ((size_t)y * ww + x) * 48;
                        for (int c = 0; c < 48; ++c)
                            dst[c] += w00 * d00[c] + w01 * d01[c] + w10 * d10[c] + w11 * d11[c];
                    }
                }
            }
        });
    };

    auto run_round = [&](const RoundCpuW& r) {
        run_intra(r.intra_a, 0);
        run_inter(r.inter_a);
        run_intra(r.intra_b, 4);
        run_inter(r.inter_b);
    };
    run_round(w.u4a);
    run_round(w.u4b);

    // Head + PixelShuffle(4) + Crop
    openfocus::parallel_bands(N, 1, num_threads, [&](int64_t n0, int64_t n1) {
        float tok_ln[48], h16[16];
        for (int n = (int)n0; n < (int)n1; ++n) {
            const float* xn = X.data() + (size_t)n * hw * 48;
            float* out_n = out_nhw + (size_t)n * np1;
            for (int ty = 0; ty < h; ++ty) {
                for (int tx = 0; tx < ww; ++tx) {
                    v3_cpu_ln48(xn + (ty * ww + tx) * 48, w.head_ln_w.data(), w.head_ln_b.data(), tok_ln);
                    v3_cpu_linear(tok_ln, w.head_w.data(), w.head_b.data(), h16, 48, 16, false);
                    for (int py = 0; py < 4; ++py) {
                        int oy = ty * 4 + py;
                        if (oy >= H) break;
                        for (int px = 0; px < 4; ++px) {
                            int ox = tx * 4 + px;
                            if (ox >= Ww) break;
                            out_n[(size_t)oy * Ww + ox] = h16[py * 4 + px];
                        }
                    }
                }
            }
        }
    });
}

std::mutex& v3_gpu_mutex() { static std::mutex mu; return mu; }
std::unique_ptr<V3OpenClEngine>& v3_gpu_instance() {
    (void)openfocus::gpu::OpenClLibrary::shared();
    static std::unique_ptr<V3OpenClEngine> eng;
    return eng;
}

std::mutex g_v3_cpu_mu;
std::unique_ptr<V3CpuWeights> g_v3_cpu;

}  // namespace

bool stackmff_v3_logits(
    const float* input_nhw,
    int N,
    int H,
    int W,
    const std::string& onnx_path,
    bool use_gpu,
    int num_threads,
    float* out_logits_nhw,
    std::string* actual_backend,
    std::string* error_out) {
    if (use_gpu) {
        try {
            std::lock_guard<std::mutex> lk(v3_gpu_mutex());
            auto& eng = v3_gpu_instance();
            if (!eng) eng = std::make_unique<V3OpenClEngine>();
            eng->ensure_weights(onnx_path);
            eng->run_logits(input_nhw, N, H, W, out_logits_nhw);
            if (actual_backend) *actual_backend = "OPENCL";
            return true;
        } catch (const std::exception& e) {
            if (error_out) *error_out = e.what();
            return false;
        }
    }

    try {
        FileKey key = make_file_key(onnx_path);
        std::lock_guard<std::mutex> lk(g_v3_cpu_mu);
        if (!g_v3_cpu || !(g_v3_cpu->key == key)) {
            g_v3_cpu = std::make_unique<V3CpuWeights>(load_v3_cpu_weights(onnx_path));
        }
        run_v3_cpu(*g_v3_cpu, input_nhw, N, H, W, num_threads, out_logits_nhw);
        if (actual_backend) *actual_backend = "CPU";
        return true;
    } catch (const std::exception& e) {
        if (error_out) *error_out = e.what();
        return false;
    }
}

void stackmff_v3_release_gpu_cache() {
    std::lock_guard<std::mutex> lk(v3_gpu_mutex());
    auto& eng = v3_gpu_instance();
    if (eng) eng->release_workspace();
}

}  // namespace openfocus::stackmff
