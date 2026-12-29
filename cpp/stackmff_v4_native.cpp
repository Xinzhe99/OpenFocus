#include "stackmff_native.hpp"
#include "gpu_opencl_runtime.hpp"
#include "onnx_mini_loader.hpp"
#include "simd_dispatch.hpp"
#include "thread_pool.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <limits>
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

std::vector<float> pack_conv_w(const TensorF32& t) {
    if (t.dims.size() < 4) throw std::runtime_error("Invalid StackMFF V4 conv weight rank");
    int Co = (int)t.dims[0], Ci = (int)t.dims[1], Kh = (int)t.dims[2], Kw = (int)t.dims[3];
    if (Co <= 0 || Ci <= 0 || Kh <= 0 || Kw <= 0
            || t.data.size() < (size_t)Co * (size_t)Ci * (size_t)Kh * (size_t)Kw) {
        throw std::runtime_error("Invalid StackMFF V4 conv weight shape");
    }
    std::vector<float> out((size_t)Kh * Kw * Ci * Co);
    for (int co = 0; co < Co; ++co)
        for (int ci = 0; ci < Ci; ++ci)
            for (int ky = 0; ky < Kh; ++ky)
                for (int kx = 0; kx < Kw; ++kx)
                    out[((ky * Kw + kx) * Ci + ci) * Co + co] =
                        t.data[((co * Ci + ci) * Kh + ky) * Kw + kx];
    return out;
}

std::vector<float> pack_dw_w(const TensorF32& t) {
    if (t.dims.size() < 4) throw std::runtime_error("Invalid StackMFF V4 depthwise weight rank");
    int C = (int)t.dims[0], Kh = (int)t.dims[2], Kw = (int)t.dims[3];
    if (C <= 0 || Kh <= 0 || Kw <= 0
            || t.data.size() < (size_t)C * (size_t)Kh * (size_t)Kw) {
        throw std::runtime_error("Invalid StackMFF V4 depthwise weight shape");
    }
    std::vector<float> out((size_t)Kh * Kw * C);
    for (int c = 0; c < C; ++c)
        for (int ky = 0; ky < Kh; ++ky)
            for (int kx = 0; kx < Kw; ++kx)
                out[(ky * Kw + kx) * C + c] = t.data[(c * Kh + ky) * Kw + kx];
    return out;
}

// ============================================================================
// OpenCL 1.2 Ultra GPU Backend for StackMFF V4 (StreamFocusNet Flash)
// ============================================================================

static const char* kV4ClSource = R"CL(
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

__kernel void v4_detail2_conv3x3_h4(
    __global const float* luma,
    __global const float4* W,
    __global const float4* B_bias,
    __global half* out4,
    const int B, const int H, const int Ww)
{
    __local float lt[20][20];
    __local float2 d2[18][18];
    int lx = get_local_id(0), ly = get_local_id(1);
    int gx0 = get_group_id(0) * 16, gy0 = get_group_id(1) * 16;
    int b = get_group_id(2);
    int fbase = b * H * Ww;

    for (int ty = ly; ty < 20; ty += 16) {
        int iy = gy0 + ty - 2;
        for (int tx = lx; tx < 20; tx += 16) {
            int ix = gx0 + tx - 2;
            lt[ty][tx] = (iy >= 0 && iy < H && ix >= 0 && ix < Ww) ? luma[fbase + iy * Ww + ix] : 0.0f;
        }
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    for (int ty = ly; ty < 18; ty += 16) {
        int iy = gy0 + ty - 1;
        for (int tx = lx; tx < 18; tx += 16) {
            int ix = gx0 + tx - 1;
            if (iy >= 0 && iy < H && ix >= 0 && ix < Ww) {
                float s = 0.0f;
                int cnt = 0;
                for (int dy = -1; dy <= 1; ++dy) {
                    int yy = iy + dy;
                    if (yy < 0 || yy >= H) continue;
                    for (int dx = -1; dx <= 1; ++dx) {
                        int xx = ix + dx;
                        if (xx < 0 || xx >= Ww) continue;
                        s += lt[ty + 1 + dy][tx + 1 + dx];
                        ++cnt;
                    }
                }
                float v = lt[ty + 1][tx + 1];
                d2[ty][tx] = (float2)(v, 4.0f * (v - s * native_recip((float)cnt)));
            } else {
                d2[ty][tx] = (float2)(0.0f);
            }
        }
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    int x = gx0 + lx, y = gy0 + ly;
    if (x >= Ww || y >= H) return;
    int obase = (fbase + y * Ww + x) * 4;
    for (int co4 = 0; co4 < 4; ++co4) {
        float4 acc = B_bias[co4];
        for (int ky = 0; ky < 3; ++ky) {
            for (int kx = 0; kx < 3; ++kx) {
                float2 xv = d2[ly + ky][lx + kx];
                int wb = (ky * 3 + kx) * 8 + co4;
                acc = fma((float4)(xv.x), W[wb + 0], acc);
                acc = fma((float4)(xv.y), W[wb + 4], acc);
            }
        }
        vstore_half4(fast_gelu_f4(acc), obase + co4, out4);
    }
}

__kernel void v4_head02_fused_h4(
    __global const half* in,
    __global const float4* W0,
    __global const float4* B0,
    __global const float4* W2,
    __global const float* B2,
    __global float* out_logits,
    const int B, const int H, const int Ww)
{
    __local float4 tile[36 * 4];
    __local float s_dot[16][4];
    int c4 = get_local_id(0);
    int p = get_local_id(1);
    int tid = p * 4 + c4;
    int gx0 = get_group_id(0) * 4;
    int gy0 = get_group_id(1) * 4;
    int b = get_group_id(2);
    int iy0 = gy0 - 1, ix0 = gx0 - 1;
    int fbase = b * H * Ww;

    for (int i = tid; i < 144; i += 64) {
        int ci = i & 3;
        int tp = i >> 2;
        int ty = tp / 6, tx = tp - ty * 6;
        int iy = iy0 + ty, ix = ix0 + tx;
        tile[i] = (iy >= 0 && iy < H && ix >= 0 && ix < Ww)
                  ? vload_half4((fbase + iy * Ww + ix) * 4 + ci, in)
                  : (float4)(0.0f);
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    int oy = gy0 + (p >> 2), ox = gx0 + (p & 3);
    int in_bounds = (oy < H && ox < Ww);
    float4 acc = B0[c4];
    if (in_bounds) {
        int ly = p >> 2, lx = p & 3;
        for (int ky = 0; ky < 3; ++ky) {
            int row_t = (ly + ky) * 6 + lx;
            for (int kx = 0; kx < 3; ++kx) {
                int t_off = (row_t + kx) * 4;
                int w_base = (ky * 3 + kx) * 64 + c4;
                for (int ci = 0; ci < 4; ++ci) {
                    float4 xv = tile[t_off + ci];
                    int wb = w_base + (ci * 4) * 4;
                    acc = fma((float4)(xv.x), W0[wb + 0], acc);
                    acc = fma((float4)(xv.y), W0[wb + 4], acc);
                    acc = fma((float4)(xv.z), W0[wb + 8], acc);
                    acc = fma((float4)(xv.w), W0[wb + 12], acc);
                }
            }
        }
        acc = fast_gelu_f4(acc);
        s_dot[p][c4] = dot(acc, W2[c4]);
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (c4 == 0 && in_bounds) {
        out_logits[fbase + oy * Ww + ox] = B2[0] + s_dot[p][0] + s_dot[p][1] + s_dot[p][2] + s_dot[p][3];
    }
}

__kernel void v4_conv3x3_tiled_h4(
    __global const half* in,
    __global const float4* W,
    __global const float4* B_bias,
    __global const float4* ln_w,
    __global const float4* ln_b,
    __global half* out,
    const int B, const int H, const int Ww, const int Ho, const int Wo,
    const int Ci4, const int Co4, const int stride, const int fuse_mode)
{
    __local float4 tile[81 * 12];
    __local float s_sum[16][12];
    __local float s_var[16][12];

    int c4 = get_local_id(0);
    int p = get_local_id(1);
    int tid = p * Co4 + c4;
    int nthreads = 16 * Co4;

    int gx0 = get_group_id(0) * 4;
    int gy0 = get_group_id(1) * 4;
    int b = get_group_id(2);

    int th = (stride == 1) ? 6 : 9;
    int tw = th;
    int iy0 = gy0 * stride - 1;
    int ix0 = gx0 * stride - 1;
    int fbase = b * H * Ww;
    int total_in = th * tw * Ci4;

    for (int i = tid; i < total_in; i += nthreads) {
        int ci = i % Ci4;
        int tp = i / Ci4;
        int ty = tp / tw;
        int tx = tp - ty * tw;
        int iy = iy0 + ty;
        int ix = ix0 + tx;
        tile[i] = (iy >= 0 && iy < H && ix >= 0 && ix < Ww)
                  ? vload_half4((fbase + iy * Ww + ix) * Ci4 + ci, in)
                  : (float4)(0.0f);
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    int oy = gy0 + (p >> 2);
    int ox = gx0 + (p & 3);
    int in_bounds = (oy < Ho && ox < Wo);
    float4 acc = B_bias[c4];
    if (in_bounds) {
        int ty_base = (p >> 2) * stride;
        int tx_base = (p & 3) * stride;
        int stride_w_k = Ci4 * 4 * Co4;
        for (int ky = 0; ky < 3; ++ky) {
            int row_t = (ty_base + ky) * tw;
            for (int kx = 0; kx < 3; ++kx) {
                int t_off = (row_t + tx_base + kx) * Ci4;
                int w_base = (ky * 3 + kx) * stride_w_k + c4;
                for (int ci = 0; ci < Ci4; ++ci) {
                    float4 xv = tile[t_off + ci];
                    int wb = w_base + (ci * 4) * Co4;
                    acc = fma((float4)(xv.x), W[wb + 0 * Co4], acc);
                    acc = fma((float4)(xv.y), W[wb + 1 * Co4], acc);
                    acc = fma((float4)(xv.z), W[wb + 2 * Co4], acc);
                    acc = fma((float4)(xv.w), W[wb + 3 * Co4], acc);
                }
            }
        }
    }

    if (fuse_mode == 2) {
        s_sum[p][c4] = acc.x + acc.y + acc.z + acc.w;
        barrier(CLK_LOCAL_MEM_FENCE);
        float mean = 0.0f;
        for (int i = 0; i < Co4; ++i) mean += s_sum[p][i];
        float invC = native_recip((float)(Co4 * 4));
        mean *= invC;
        float4 d = acc - (float4)(mean);
        s_var[p][c4] = dot(d, d);
        barrier(CLK_LOCAL_MEM_FENCE);
        float var = 0.0f;
        for (int i = 0; i < Co4; ++i) var += s_var[p][i];
        float inv = native_rsqrt(var * invC + 1e-6f);
        acc = fast_gelu_f4(fma(d * inv, ln_w[c4], ln_b[c4]));
    } else if (fuse_mode == 1) {
        acc = fast_gelu_f4(acc);
    }

    if (in_bounds) {
        vstore_half4(acc, ((b * Ho + oy) * Wo + ox) * Co4 + c4, out);
    }
}

__kernel void v4_dwconv_ln_tiled_h4(
    __global const half* in,
    __global const float4* W,
    __global const float4* B_bias,
    __global const float4* ln_w,
    __global const float4* ln_b,
    __global half* out,
    const int B, const int H, const int Ww, const int C4, const int K, const int fuse_ln)
{
    __local float4 tile[100 * 12];
    __local float s_sum[16][12];
    __local float s_var[16][12];

    int c4 = get_local_id(0);
    int p = get_local_id(1);
    int tid = p * C4 + c4;
    int nthreads = 16 * C4;

    int gx0 = get_group_id(0) * 4;
    int gy0 = get_group_id(1) * 4;
    int b = get_group_id(2);
    int pad = K >> 1;
    int tw = 4 + 2 * pad;
    int fbase = b * H * Ww;
    int total_in = tw * tw * C4;

    for (int i = tid; i < total_in; i += nthreads) {
        int ci = i % C4;
        int tp = i / C4;
        int ty = tp / tw;
        int tx = tp - ty * tw;
        int iy = gy0 + ty - pad;
        int ix = gx0 + tx - pad;
        tile[i] = (iy >= 0 && iy < H && ix >= 0 && ix < Ww)
                  ? vload_half4((fbase + iy * Ww + ix) * C4 + ci, in)
                  : (float4)(0.0f);
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    int oy = gy0 + (p >> 2);
    int ox = gx0 + (p & 3);
    int in_bounds = (oy < H && ox < Ww);
    float4 acc = B_bias[c4];
    if (in_bounds) {
        int ly = p >> 2, lx = p & 3;
        for (int ky = 0; ky < K; ++ky) {
            int row_t = (ly + ky) * tw + lx;
            int wrow = ky * K;
            for (int kx = 0; kx < K; ++kx) {
                acc = fma(tile[(row_t + kx) * C4 + c4], W[(wrow + kx) * C4 + c4], acc);
            }
        }
    }

    if (fuse_ln) {
        s_sum[p][c4] = acc.x + acc.y + acc.z + acc.w;
        barrier(CLK_LOCAL_MEM_FENCE);
        float mean = 0.0f;
        for (int i = 0; i < C4; ++i) mean += s_sum[p][i];
        float invC = native_recip((float)(C4 * 4));
        mean *= invC;
        float4 d = acc - (float4)(mean);
        s_var[p][c4] = dot(d, d);
        barrier(CLK_LOCAL_MEM_FENCE);
        float var = 0.0f;
        for (int i = 0; i < C4; ++i) var += s_var[p][i];
        float inv = native_rsqrt(var * invC + 1e-6f);
        acc = fma(d * inv, ln_w[c4], ln_b[c4]);
    }

    if (in_bounds) {
        vstore_half4(acc, (fbase + oy * Ww + ox) * C4 + c4, out);
    }
}

__kernel void v4_ln_coop_h4(
    __global const half* in,
    __global const half* res,
    __global const float4* ln_w,
    __global const float4* ln_b,
    __global const float4* gam,
    __global half* out,
    const int npix, const int C4, const int mode)
{
    __local float s_sum[16][12];
    __local float s_var[16][12];
    int c4 = get_local_id(0);
    int ly = get_local_id(1);
    int p = get_group_id(0) * 16 + ly;
    float4 x = (p < npix) ? vload_half4(p * C4 + c4, in) : (float4)(0.0f);
    s_sum[ly][c4] = x.x + x.y + x.z + x.w;
    barrier(CLK_LOCAL_MEM_FENCE);
    float mean = 0.0f;
    for (int i = 0; i < C4; ++i) mean += s_sum[ly][i];
    float invC = native_recip((float)(C4 * 4));
    mean *= invC;
    float4 d = x - (float4)(mean);
    s_var[ly][c4] = dot(d, d);
    barrier(CLK_LOCAL_MEM_FENCE);
    float var = 0.0f;
    for (int i = 0; i < C4; ++i) var += s_var[ly][i];
    float inv = native_rsqrt(var * invC + 1e-6f);
    if (p < npix) {
        float4 y = fma(d * inv, ln_w[c4], ln_b[c4]);
        if (mode == 1) y = fast_gelu_f4(y);
        else if (mode == 2) y = fma(gam[c4], fast_gelu_f4(y), vload_half4(p * C4 + c4, res));
        vstore_half4(y, p * C4 + c4, out);
    }
}

__kernel void v4_gemm_h4(
    __global const half* X, __global const float4* W, __global const float4* B,
    __global const half* res, __global const float4* gam, __global half* Y,
    const int M, const int K4, const int N4,
    const int has_bias, const int apply_gelu, const int res_mode)
{
    __local float4 As[64][8];
    __local float4 Bs[32][8];
    int lx = get_local_id(0), ly = get_local_id(1);
    int n4 = get_group_id(1) * 8 + lx;
    int gy = get_group_id(0) * 64;
    int m0 = gy + ly, m1 = m0 + 16, m2 = m0 + 32, m3 = m0 + 48;
    float4 a0 = (has_bias && n4 < N4) ? B[n4] : (float4)(0.0f);
    float4 a1 = a0, a2 = a0, a3 = a0;
    for (int kt4 = 0; kt4 < K4; kt4 += 8) {
        int k4 = kt4 + lx;
        As[ly + 0][lx]  = (m0 < M && k4 < K4) ? vload_half4(m0 * K4 + k4, X) : (float4)(0.0f);
        As[ly + 16][lx] = (m1 < M && k4 < K4) ? vload_half4(m1 * K4 + k4, X) : (float4)(0.0f);
        As[ly + 32][lx] = (m2 < M && k4 < K4) ? vload_half4(m2 * K4 + k4, X) : (float4)(0.0f);
        As[ly + 48][lx] = (m3 < M && k4 < K4) ? vload_half4(m3 * K4 + k4, X) : (float4)(0.0f);
        int kb0 = kt4 * 4 + ly, kb1 = kb0 + 16;
        Bs[ly + 0][lx]  = (kb0 < K4 * 4 && n4 < N4) ? W[kb0 * N4 + n4] : (float4)(0.0f);
        Bs[ly + 16][lx] = (kb1 < K4 * 4 && n4 < N4) ? W[kb1 * N4 + n4] : (float4)(0.0f);
        barrier(CLK_LOCAL_MEM_FENCE);
        int jlim = min(8, K4 - kt4);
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
        float4 g = (res_mode == 2) ? gam[n4] : (float4)(1.0f);
        if (m0 < M) { int o = m0 * N4 + n4; if (res_mode == 1) a0 += vload_half4(o, res); else if (res_mode == 2) a0 = fma(g, a0, vload_half4(o, res)); vstore_half4(a0, o, Y); }
        if (m1 < M) { int o = m1 * N4 + n4; if (res_mode == 1) a1 += vload_half4(o, res); else if (res_mode == 2) a1 = fma(g, a1, vload_half4(o, res)); vstore_half4(a1, o, Y); }
        if (m2 < M) { int o = m2 * N4 + n4; if (res_mode == 1) a2 += vload_half4(o, res); else if (res_mode == 2) a2 = fma(g, a2, vload_half4(o, res)); vstore_half4(a2, o, Y); }
        if (m3 < M) { int o = m3 * N4 + n4; if (res_mode == 1) a3 += vload_half4(o, res); else if (res_mode == 2) a3 = fma(g, a3, vload_half4(o, res)); vstore_half4(a3, o, Y); }
    }
}

__kernel void v4_gemm_n4_h4(
    __global const half* X, __global const float4* W, __global const float4* B,
    __global half* Y, const int M, const int K4, const int N4, const int has_bias, const int apply_gelu)
{
    __local float4 As[64][4];
    __local float4 Bs[16][4];
    int lx = get_local_id(0), ly = get_local_id(1);
    int n4 = lx;
    int gy = get_group_id(0) * 64;
    int m0 = gy + ly, m1 = m0 + 32;
    float4 a0 = (has_bias && n4 < N4) ? B[n4] : (float4)(0.0f);
    float4 a1 = a0;
    for (int kt4 = 0; kt4 < K4; kt4 += 4) {
        int k4 = kt4 + lx;
        As[ly + 0][lx]  = (m0 < M && k4 < K4) ? vload_half4(m0 * K4 + k4, X) : (float4)(0.0f);
        As[ly + 32][lx] = (m1 < M && k4 < K4) ? vload_half4(m1 * K4 + k4, X) : (float4)(0.0f);
        if (ly < 16) {
            int kb = kt4 * 4 + ly;
            Bs[ly][lx] = (kb < K4 * 4 && n4 < N4) ? W[kb * N4 + n4] : (float4)(0.0f);
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        int jlim = min(4, K4 - kt4);
        for (int j = 0; j < jlim; ++j) {
            float4 x0 = As[ly + 0][j], x1 = As[ly + 32][j];
            float4 b0 = Bs[j * 4 + 0][lx], b1 = Bs[j * 4 + 1][lx], b2 = Bs[j * 4 + 2][lx], b3 = Bs[j * 4 + 3][lx];
            a0 = fma((float4)(x0.x), b0, a0); a1 = fma((float4)(x1.x), b0, a1);
            a0 = fma((float4)(x0.y), b1, a0); a1 = fma((float4)(x1.y), b1, a1);
            a0 = fma((float4)(x0.z), b2, a0); a1 = fma((float4)(x1.z), b2, a1);
            a0 = fma((float4)(x0.w), b3, a0); a1 = fma((float4)(x1.w), b3, a1);
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (n4 < N4) {
        if (apply_gelu) { a0 = fast_gelu_f4(a0); a1 = fast_gelu_f4(a1); }
        if (m0 < M) vstore_half4(a0, m0 * N4 + n4, Y);
        if (m1 < M) vstore_half4(a1, m1 * N4 + n4, Y);
    }
}

__kernel void v4_bilinear_h4(
    __global const half* in, __global const half* skip, __global half* out,
    const int B, const int sh, const int sw, const int dh, const int dw,
    const int C4, const int has_skip)
{
    int gid = get_global_id(0);
    int total = B * dh * dw * C4;
    if (gid >= total) return;
    int c4 = gid % C4;
    int t = gid / C4;
    int x = t % dw; t /= dw;
    int y = t % dh;
    int b = t / dh;
    float sy = clamp(((float)y + 0.5f) * ((float)sh / (float)dh) - 0.5f, 0.0f, (float)(sh - 1));
    float sx = clamp(((float)x + 0.5f) * ((float)sw / (float)dw) - 0.5f, 0.0f, (float)(sw - 1));
    int iy0 = (int)sy, iy1 = min(iy0 + 1, sh - 1);
    int ix0 = (int)sx, ix1 = min(ix0 + 1, sw - 1);
    float fy = sy - (float)iy0, fx = sx - (float)ix0;
    int fbase = b * sh * sw;
    float4 v = (1.0f - fy) * (1.0f - fx) * vload_half4((fbase + iy0 * sw + ix0) * C4 + c4, in);
    v = fma((1.0f - fy) * fx, vload_half4((fbase + iy0 * sw + ix1) * C4 + c4, in), v);
    v = fma(fy * (1.0f - fx), vload_half4((fbase + iy1 * sw + ix0) * C4 + c4, in), v);
    v = fma(fy * fx, vload_half4((fbase + iy1 * sw + ix1) * C4 + c4, in), v);
    if (has_skip) v += vload_half4(gid, skip);
    vstore_half4(v, gid, out);
}

__kernel void v4_hc_accum_b_h4(
    __global const half* e2, __global float4* h_max, __global float4* h_sum,
    const int B, const int elems4, const int first)
{
    int i = get_global_id(0);
    if (i >= elems4) return;
    float4 mx = first ? vload_half4(i, e2) : h_max[i];
    float4 sm = first ? (float4)(0.0f) : h_sum[i];
    for (int b = 0; b < B; ++b) {
        float4 v = vload_half4(b * elems4 + i, e2);
        mx = fmax(mx, v);
        sm += v;
    }
    h_max[i] = mx; h_sum[i] = sm;
}

__kernel void v4_cl_stats_b_h4(
    __global const half* f4, __global float4* c_max, __global float4* c_sum, __global float4* c_sumsq,
    const int B, const int elems4, const int first)
{
    int i = get_global_id(0);
    if (i >= elems4) return;
    float4 mx = first ? vload_half4(i, f4) : c_max[i];
    float4 sm = first ? (float4)(0.0f) : c_sum[i];
    float4 sq = first ? (float4)(0.0f) : c_sumsq[i];
    for (int b = 0; b < B; ++b) {
        float4 v = vload_half4(b * elems4 + i, f4);
        mx = fmax(mx, v); sm += v; sq = fma(v, v, sq);
    }
    c_max[i] = mx; c_sum[i] = sm; c_sumsq[i] = sq;
}

__kernel void v4_cl_proto_b_h4(
    __global const half* q_raw, __global const half* v_raw,
    __global float4* c_peak, __global float4* c_mass, __global float4* c_pnum,
    const int B, const int np4, const int first)
{
    int c4 = get_local_id(0);
    int ly = get_local_id(1);
    int p = get_group_id(0) * 16 + ly;
    if (p >= np4) return;

    float4 pk = first ? (float4)(-1e30f) : c_peak[p];
    float4 ms = first ? (float4)(0.0f) : c_mass[p];
    int pb = p * 48;
    float4 pn0 = first ? (float4)(0.0f) : c_pnum[pb + 0 * 12 + c4];
    float4 pn1 = first ? (float4)(0.0f) : c_pnum[pb + 1 * 12 + c4];
    float4 pn2 = first ? (float4)(0.0f) : c_pnum[pb + 2 * 12 + c4];
    float4 pn3 = first ? (float4)(0.0f) : c_pnum[pb + 3 * 12 + c4];

    for (int b = 0; b < B; ++b) {
        float4 ql = vload_half4(b * np4 + p, q_raw) * 0.14433756729740643f;
        int is_first = (first && b == 0);
        float4 new_p = is_first ? ql : fmax(pk, ql);
        float4 osc = is_first ? (float4)(0.0f) : native_exp(pk - new_p);
        float4 wt = native_exp(ql - new_p);
        pk = new_p;
        ms = is_first ? wt : fma(ms, osc, wt);
        float4 vv = vload_half4((b * np4 + p) * 12 + c4, v_raw);
        pn0 = is_first ? (vv * wt.x) : fma(pn0, (float4)(osc.x), vv * wt.x);
        pn1 = is_first ? (vv * wt.y) : fma(pn1, (float4)(osc.y), vv * wt.y);
        pn2 = is_first ? (vv * wt.z) : fma(pn2, (float4)(osc.z), vv * wt.z);
        pn3 = is_first ? (vv * wt.w) : fma(pn3, (float4)(osc.w), vv * wt.w);
    }
    c_pnum[pb + 0 * 12 + c4] = pn0;
    c_pnum[pb + 1 * 12 + c4] = pn1;
    c_pnum[pb + 2 * 12 + c4] = pn2;
    c_pnum[pb + 3 * 12 + c4] = pn3;
    if (c4 == 0) { c_peak[p] = pk; c_mass[p] = ms; }
}

__kernel void v4_scale_f4(__global float4* buf, const int elems4, const float s) {
    int i = get_global_id(0);
    if (i < elems4) buf[i] *= s;
}

__kernel void v4_finalize_summaries_h4(
    __global const float4* c_max, __global const float4* c_sum, __global const float4* c_sumsq,
    __global const float4* c_mass, __global const float4* c_pnum,
    __global float4* c_mean, __global float4* c_std, __global half* protos_h, __global half* su_cat_h,
    const int np4, const float invN)
{
    int c4 = get_local_id(0);
    int ly = get_local_id(1);
    int p = get_group_id(0) * 16 + ly;
    if (p >= np4) return;
    int b12 = p * 12, b48 = p * 48, b84 = p * 84;
    float4 mx = c_max[b12 + c4];
    float4 mn = c_sum[b12 + c4] * invN;
    float4 vr = fmax((float4)(0.0f), c_sumsq[b12 + c4] * invN - mn * mn);
    float4 sd = sqrt(vr + (float4)(1e-6f));
    c_mean[b12 + c4] = mn;
    c_std[b12 + c4] = sd;
    vstore_half4(mx, b84 + c4, su_cat_h);
    vstore_half4(mn, b84 + 12 + c4, su_cat_h);
    vstore_half4(sd, b84 + 24 + c4, su_cat_h);

    float4 ms = fmax(c_mass[p], (float4)(1e-12f));
    float im[4] = {1.0f / ms.x, 1.0f / ms.y, 1.0f / ms.z, 1.0f / ms.w};
    for (int k = 0; k < 4; ++k) {
        float4 pv = c_pnum[b48 + k * 12 + c4] * im[k];
        vstore_half4(pv, b48 + k * 12 + c4, protos_h);
        vstore_half4(pv, b84 + 36 + k * 12 + c4, su_cat_h);
    }
}

__kernel void v4_cl_attn_cat_b_h4(
    __global const half* f4, __global const half* lq,
    __global const float4* c_max, __global const float4* c_mean, __global const float4* c_std,
    __global const half* ref_feat, __global const half* pk, __global const half* pv,
    __global half* cat4, const int B, const int np4)
{
    __local float4 s_dot[16][12];
    int c4 = get_local_id(0);
    int ly = get_local_id(1);
    int gid = get_group_id(0) * 16 + ly;
    int valid = (gid < B * np4);
    int p = valid ? (gid % np4) : 0;
    int b12_g = gid * 12, b12_p = p * 12, b48_p = p * 48, b72_g = gid * 72;

    if (valid) {
        float4 fv = vload_half4(b12_g + c4, f4);
        vstore_half4(fv, b72_g + c4, cat4);
        vstore_half4(fv - c_max[b12_p + c4], b72_g + 12 + c4, cat4);
        vstore_half4(fv - c_mean[b12_p + c4], b72_g + 24 + c4, cat4);
        vstore_half4(fv - vload_half4(b12_p + c4, ref_feat), b72_g + 36 + c4, cat4);
        vstore_half4(c_std[b12_p + c4], b72_g + 48 + c4, cat4);

        float4 qv = vload_half4(b12_g + c4, lq);
        float d0 = dot(qv, vload_half4(b48_p + 0 * 12 + c4, pk));
        float d1 = dot(qv, vload_half4(b48_p + 1 * 12 + c4, pk));
        float d2 = dot(qv, vload_half4(b48_p + 2 * 12 + c4, pk));
        float d3 = dot(qv, vload_half4(b48_p + 3 * 12 + c4, pk));
        s_dot[ly][c4] = (float4)(d0, d1, d2, d3);
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    if (valid) {
        int hb = (c4 >> 2) * 4;
        float4 sc = (s_dot[ly][hb + 0] + s_dot[ly][hb + 1] + s_dot[ly][hb + 2] + s_dot[ly][hb + 3]) * 0.25f;
        float mx = fmax(fmax(sc.x, sc.y), fmax(sc.z, sc.w));
        float4 ex = native_exp(sc - (float4)(mx));
        float4 w = ex * native_recip(ex.x + ex.y + ex.z + ex.w);
        float4 acc = w.x * vload_half4(b48_p + 0 * 12 + c4, pv);
        acc = fma(w.y, vload_half4(b48_p + 1 * 12 + c4, pv), acc);
        acc = fma(w.z, vload_half4(b48_p + 2 * 12 + c4, pv), acc);
        acc = fma(w.w, vload_half4(b48_p + 3 * 12 + c4, pv), acc);
        vstore_half4(acc, b72_g + 60 + c4, cat4);
    }
}

__kernel void v4_hc_cat_b_h4(
    __global const half* e2, __global const float4* h_max, __global const float4* h_mean,
    __global half* hc_cat, const int B, const int np2)
{
    int c4 = get_local_id(0);
    int ly = get_local_id(1);
    int gid = get_group_id(0) * 16 + ly;
    if (gid >= B * np2) return;
    int p = gid % np2;
    int b8_g = gid * 8, b8_p = p * 8, b24_g = gid * 24;
    float4 v = vload_half4(b8_g + c4, e2);
    vstore_half4(v, b24_g + c4, hc_cat);
    vstore_half4(v - h_max[b8_p + c4], b24_g + 8 + c4, hc_cat);
    vstore_half4(v - h_mean[b8_p + c4], b24_g + 16 + c4, hc_cat);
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
        if (this != &o) { release(); lib = o.lib; mem = o.mem; bytes = o.bytes; o.mem = nullptr; o.bytes = 0; }
        return *this;
    }
    void release() { if (mem && lib) { lib->api().release_mem_object(mem); mem = nullptr; bytes = 0; } }
    ~ClBuf() { release(); }
};

struct ClConvNeXtW {
    int C = 0, K = 0;
    ClBuf dw_w, dw_b, norm_w, norm_b, pw1_w, pw1_b, pw2_w, pw2_b, gamma;
};

struct V4OpenClEngine {
    std::unique_ptr<OpenClContext> ctx;
    const OpenClLibrary* lib = nullptr;
    openfocus::gpu::cl::cl_command_queue q = nullptr;
    std::unordered_map<std::string, openfocus::gpu::cl::cl_kernel> K;
    ClBuf dummy_buf;
    FileKey loaded_key;

    ClBuf e1_c0_w, e1_c0_b, e1_dw_w, e1_dw_b, e1_pw_w, e1_pw_b;
    ClBuf e2_c0_w, e2_c0_b, e2_ln_w, e2_ln_b; ClConvNeXtW e2_blk;
    ClBuf e4_c0_w, e4_c0_b, e4_ln_w, e4_ln_b; ClConvNeXtW e4_blk;
    ClBuf pms_d0_w, pms_d0_b, pms_ln_w, pms_ln_b; ClConvNeXtW pms_blk;
    ClBuf pms_proj_w, pms_proj_b, pms_gamma;
    ClBuf hc_fp_w, hc_fp_b, hc_ln_w, hc_ln_b, hc_gamma; ClConvNeXtW hc_ref;
    ClBuf cl_in_w, cl_in_b, cl_sq_w, cl_sv_w;
    ClBuf su_in_w, su_in_b; ClConvNeXtW su_iblk;
    ClBuf su_d8_w, su_d8_b, su_d8_ln_w, su_d8_ln_b; ClConvNeXtW su_d8_blk;
    ClBuf su_d16_w, su_d16_b, su_d16_ln_w, su_d16_ln_b; ClConvNeXtW su_d16_blk;
    ClBuf su_u8_w, su_u8_b, su_u4_w, su_u4_b;
    ClBuf su_ref_w, su_ref_b, su_pdelta_w, su_pdelta_b, su_pk_w, su_pv_w;
    ClBuf cl_out_w, cl_out_b, cl_lq_w, cl_fp_w, cl_fp_b, cl_fp_ln_w, cl_fp_ln_b, cl_gamma;
    ClBuf ms_d8_w, ms_d8_b, ms_d8_ln_w, ms_d8_ln_b; ClConvNeXtW ms_d8_blk;
    ClBuf ms_d16_w, ms_d16_b, ms_d16_ln_w, ms_d16_ln_b; ClConvNeXtW ms_d16_blk;
    ClBuf ms_u8_w, ms_u8_b, ms_out_w, ms_out_b, cl_gamma_ms; ClConvNeXtW cl_ref;
    ClBuf up2_w, up2_b, dec2_dw_w, dec2_dw_b, dec2_pw_w, dec2_pw_b;
    ClBuf up1_w, up1_b, head0_w, head0_b, head2_w, head2_b;

    struct Workspace {
        int N = 0, H = 0, Ww = 0, BcMax = 0;
        bool cache_e1 = false, cache_e2_f4 = false;
        ClBuf d_luma, d_e1, d_e1_t;
        ClBuf d_e2_t1, d_e2_t2, d_e2_hid;
        ClBuf d_e4_t1, d_e4_t2, d_e4_t3, d_e4_hid;
        ClBuf d_pms_d, d_pms_b, d_pms_t1, d_pms_t2, d_pms_up;
        ClBuf d_fn, d_qraw, d_vraw;
        ClBuf d_hmax, d_hsum, d_cmax, d_csum, d_csumsq, d_cpeak, d_cmass, d_cpnum;
        ClBuf d_cmean, d_cstd, d_protos, d_sucat;
        ClBuf d_s4a, d_s4, d_s8a, d_s8, d_s8t, d_s8h, d_s16a, d_s16, d_s16t, d_s16h, d_u8, d_u4;
        ClBuf d_ref, d_pdelta, d_pk, d_pv;
        ClBuf d_cat4, d_f4u, d_f4r, d_m16a, d_m16, d_m16t1, d_m16t2, d_mu8;
        ClBuf d_hccat, d_e2u, d_e2r, d_up2p, d_u2, d_d2, d_up1p, d_u1, d_log;
        std::vector<ClBuf> e1_cache, e2_cache, f4_cache;
        ClBuf d_e2_cur, d_f4_cur;
    } ws;

    ClBuf make_ro(const std::vector<float>& v) {
        using namespace openfocus::gpu::cl;
        ClBuf b; b.lib = lib; b.bytes = std::max<size_t>(16, v.size() * sizeof(float));
        cl_int err = 0;
        b.mem = lib->api().create_buffer(ctx->context(), kMemReadOnly | kMemCopyHostPtr,
                                         b.bytes, const_cast<float*>(v.data()), &err);
        if (err != kSuccess || !b.mem) throw std::runtime_error("OpenCL create_buffer ro failed");
        return b;
    }
    ClBuf make_rw_f32(size_t floats) {
        using namespace openfocus::gpu::cl;
        ClBuf b; b.lib = lib; b.bytes = std::max<size_t>(16, floats * sizeof(float));
        cl_int err = 0;
        b.mem = lib->api().create_buffer(ctx->context(), kMemReadWrite, b.bytes, nullptr, &err);
        if (err != kSuccess || !b.mem) throw std::runtime_error("OpenCL create_buffer rw f32 failed");
        return b;
    }
    ClBuf make_rw_f16(size_t halfs) {
        using namespace openfocus::gpu::cl;
        ClBuf b; b.lib = lib; b.bytes = std::max<size_t>(16, halfs * 2);
        cl_int err = 0;
        b.mem = lib->api().create_buffer(ctx->context(), kMemReadWrite, b.bytes, nullptr, &err);
        if (err != kSuccess || !b.mem) throw std::runtime_error("OpenCL create_buffer rw f16 failed");
        return b;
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
        if (!ctx->program_cache().get_or_build(kV4ClSource, opts, prog, &log)) {
            throw std::runtime_error("OpenCL V4 program build failed: " + log);
        }
        for (const char* name : {
            "v4_detail2_conv3x3_h4", "v4_head02_fused_h4", "v4_conv3x3_tiled_h4", "v4_dwconv_ln_tiled_h4",
            "v4_ln_coop_h4", "v4_gemm_h4", "v4_gemm_n4_h4", "v4_bilinear_h4",
            "v4_hc_accum_b_h4", "v4_cl_stats_b_h4", "v4_cl_proto_b_h4", "v4_scale_f4",
            "v4_finalize_summaries_h4", "v4_cl_attn_cat_b_h4", "v4_hc_cat_b_h4"
        }) {
            openfocus::gpu::cl::cl_kernel kern = nullptr;
            if (!ctx->program_cache().get_kernel(kV4ClSource, opts, name, kern, &log)) {
                throw std::runtime_error(std::string("OpenCL V4 kernel missing: ") + name);
            }
            K[name] = kern;
        }
        dummy_buf = make_rw_f32(4);
    }

    void ensure_weights(const std::string& onnx_path) {
        init_context();
        FileKey key = make_file_key(onnx_path);
        if (key == loaded_key && e1_c0_w.mem != nullptr) return;

        auto M = openfocus::onnx_mini::load_onnx_f32_initializers(onnx_path);
        auto get = [&](const std::string& k) -> const TensorF32& { return M.at(k); };
        auto load_cnx = [&](const std::string& p, int C, int Ks) {
            ClConvNeXtW w; w.C = C; w.K = Ks;
            w.dw_w = make_ro(pack_dw_w(get(p + ".dw.weight"))); w.dw_b = make_ro(get(p + ".dw.bias").data);
            w.norm_w = make_ro(get(p + ".norm.weight").data);   w.norm_b = make_ro(get(p + ".norm.bias").data);
            w.pw1_w = make_ro(pack_conv_w(get(p + ".pw1.weight"))); w.pw1_b = make_ro(get(p + ".pw1.bias").data);
            w.pw2_w = make_ro(pack_conv_w(get(p + ".pw2.weight"))); w.pw2_b = make_ro(get(p + ".pw2.bias").data);
            w.gamma = make_ro(get(p + ".gamma").data);
            return w;
        };

        e1_c0_w = make_ro(pack_conv_w(get("net.enc1.0.weight"))); e1_c0_b = make_ro(get("net.enc1.0.bias").data);
        e1_dw_w = make_ro(pack_dw_w(get("net.enc1.2.weight")));   e1_dw_b = make_ro(get("net.enc1.2.bias").data);
        e1_pw_w = make_ro(pack_conv_w(get("net.enc1.3.weight"))); e1_pw_b = make_ro(get("net.enc1.3.bias").data);
        e2_c0_w = make_ro(pack_conv_w(get("net.enc2.0.weight"))); e2_c0_b = make_ro(get("net.enc2.0.bias").data);
        e2_ln_w = make_ro(get("net.enc2.1.weight").data);         e2_ln_b = make_ro(get("net.enc2.1.bias").data);
        e2_blk = load_cnx("net.enc2.3", 32, 5);
        e4_c0_w = make_ro(pack_conv_w(get("net.enc4.0.weight"))); e4_c0_b = make_ro(get("net.enc4.0.bias").data);
        e4_ln_w = make_ro(get("net.enc4.1.weight").data);         e4_ln_b = make_ro(get("net.enc4.1.bias").data);
        e4_blk = load_cnx("net.enc4.3", 48, 7);
        pms_d0_w = make_ro(pack_conv_w(get("net.enc4.4.down.0.weight"))); pms_d0_b = make_ro(get("net.enc4.4.down.0.bias").data);
        pms_ln_w = make_ro(get("net.enc4.4.down.1.weight").data);         pms_ln_b = make_ro(get("net.enc4.4.down.1.bias").data);
        pms_blk = load_cnx("net.enc4.4.down.3", 24, 7);
        pms_proj_w = make_ro(pack_conv_w(get("net.enc4.4.proj.weight"))); pms_proj_b = make_ro(get("net.enc4.4.proj.bias").data);
        pms_gamma = make_ro(get("net.enc4.4.gamma").data);

        hc_fp_w = make_ro(pack_conv_w(get("net.half_cross_blk.fuse_proj.0.weight"))); hc_fp_b = make_ro(get("net.half_cross_blk.fuse_proj.0.bias").data);
        hc_ln_w = make_ro(get("net.half_cross_blk.fuse_proj.1.weight").data);         hc_ln_b = make_ro(get("net.half_cross_blk.fuse_proj.1.bias").data);
        hc_gamma = make_ro(get("net.half_cross_blk.gamma").data);
        hc_ref = load_cnx("net.half_cross_blk.refine", 32, 5);

        cl_in_w = make_ro(get("net.cross_layers.0.in_norm.weight").data);  cl_in_b = make_ro(get("net.cross_layers.0.in_norm.bias").data);
        cl_sq_w = make_ro(pack_conv_w(get("net.cross_layers.0.summary_q.weight")));
        cl_sv_w = make_ro(pack_conv_w(get("net.cross_layers.0.summary_v.weight")));

        su_in_w = make_ro(pack_conv_w(get("net.cross_layers.0.summary_unet.in_proj.weight"))); su_in_b = make_ro(get("net.cross_layers.0.summary_unet.in_proj.bias").data);
        su_iblk = load_cnx("net.cross_layers.0.summary_unet.in_block", 48, 7);
        su_d8_w = make_ro(pack_conv_w(get("net.cross_layers.0.summary_unet.down8.0.weight"))); su_d8_b = make_ro(get("net.cross_layers.0.summary_unet.down8.0.bias").data);
        su_d8_ln_w = make_ro(get("net.cross_layers.0.summary_unet.down8.1.weight").data);      su_d8_ln_b = make_ro(get("net.cross_layers.0.summary_unet.down8.1.bias").data);
        su_d8_blk = load_cnx("net.cross_layers.0.summary_unet.down8.3", 48, 7);
        su_d16_w = make_ro(pack_conv_w(get("net.cross_layers.0.summary_unet.down16.0.weight"))); su_d16_b = make_ro(get("net.cross_layers.0.summary_unet.down16.0.bias").data);
        su_d16_ln_w = make_ro(get("net.cross_layers.0.summary_unet.down16.1.weight").data);      su_d16_ln_b = make_ro(get("net.cross_layers.0.summary_unet.down16.1.bias").data);
        su_d16_blk = load_cnx("net.cross_layers.0.summary_unet.down16.3", 48, 7);
        su_u8_w = make_ro(pack_conv_w(get("net.cross_layers.0.summary_unet.up8.0.weight"))); su_u8_b = make_ro(get("net.cross_layers.0.summary_unet.up8.0.bias").data);
        su_u4_w = make_ro(pack_conv_w(get("net.cross_layers.0.summary_unet.up4.0.weight"))); su_u4_b = make_ro(get("net.cross_layers.0.summary_unet.up4.0.bias").data);
        su_ref_w = make_ro(pack_conv_w(get("net.cross_layers.0.summary_unet.ref_out.weight"))); su_ref_b = make_ro(get("net.cross_layers.0.summary_unet.ref_out.bias").data);
        su_pdelta_w = make_ro(pack_conv_w(get("net.cross_layers.0.summary_unet.proto_delta.weight"))); su_pdelta_b = make_ro(get("net.cross_layers.0.summary_unet.proto_delta.bias").data);
        su_pk_w = make_ro(pack_conv_w(get("net.cross_layers.0.summary_unet.proto_k.weight")));
        su_pv_w = make_ro(pack_conv_w(get("net.cross_layers.0.summary_unet.proto_v.weight")));

        cl_out_w = make_ro(get("net.cross_layers.0.out_norm.weight").data); cl_out_b = make_ro(get("net.cross_layers.0.out_norm.bias").data);
        cl_lq_w = make_ro(pack_conv_w(get("net.cross_layers.0.layer_q.weight")));
        cl_fp_w = make_ro(pack_conv_w(get("net.cross_layers.0.fuse_proj.0.weight"))); cl_fp_b = make_ro(get("net.cross_layers.0.fuse_proj.0.bias").data);
        cl_fp_ln_w = make_ro(get("net.cross_layers.0.fuse_proj.1.weight").data);      cl_fp_ln_b = make_ro(get("net.cross_layers.0.fuse_proj.1.bias").data);
        cl_gamma = make_ro(get("net.cross_layers.0.gamma").data);

        ms_d8_w = make_ro(pack_conv_w(get("net.cross_layers.0.ms_down8.0.weight"))); ms_d8_b = make_ro(get("net.cross_layers.0.ms_down8.0.bias").data);
        ms_d8_ln_w = make_ro(get("net.cross_layers.0.ms_down8.1.weight").data);      ms_d8_ln_b = make_ro(get("net.cross_layers.0.ms_down8.1.bias").data);
        ms_d8_blk = load_cnx("net.cross_layers.0.ms_down8.3", 24, 7);
        ms_d16_w = make_ro(pack_conv_w(get("net.cross_layers.0.ms_down16.0.weight"))); ms_d16_b = make_ro(get("net.cross_layers.0.ms_down16.0.bias").data);
        ms_d16_ln_w = make_ro(get("net.cross_layers.0.ms_down16.1.weight").data);      ms_d16_ln_b = make_ro(get("net.cross_layers.0.ms_down16.1.bias").data);
        ms_d16_blk = load_cnx("net.cross_layers.0.ms_down16.3", 24, 5);
        ms_u8_w = make_ro(pack_conv_w(get("net.cross_layers.0.ms_up8.0.weight"))); ms_u8_b = make_ro(get("net.cross_layers.0.ms_up8.0.bias").data);
        ms_out_w = make_ro(pack_conv_w(get("net.cross_layers.0.ms_out.weight"))); ms_out_b = make_ro(get("net.cross_layers.0.ms_out.bias").data);
        cl_gamma_ms = make_ro(get("net.cross_layers.0.gamma_ms").data);
        cl_ref = load_cnx("net.cross_layers.0.refine", 48, 7);

        up2_w = make_ro(pack_conv_w(get("net.up2_proj.weight"))); up2_b = make_ro(get("net.up2_proj.bias").data);
        dec2_dw_w = make_ro(pack_dw_w(get("net.dec2.0.weight"))); dec2_dw_b = make_ro(get("net.dec2.0.bias").data);
        dec2_pw_w = make_ro(pack_conv_w(get("net.dec2.1.weight"))); dec2_pw_b = make_ro(get("net.dec2.1.bias").data);
        up1_w = make_ro(pack_conv_w(get("net.up1_proj.weight"))); up1_b = make_ro(get("net.up1_proj.bias").data);
        head0_w = make_ro(pack_conv_w(get("net.head.0.weight"))); head0_b = make_ro(get("net.head.0.bias").data);
        head2_w = make_ro(pack_conv_w(get("net.head.2.weight"))); head2_b = make_ro(get("net.head.2.bias").data);
        loaded_key = key;
    }

    template <typename T>
    void set_arg(openfocus::gpu::cl::cl_kernel k, openfocus::gpu::cl::cl_uint idx, const T& v) {
        if (lib->api().set_kernel_arg(k, idx, sizeof(T), &v) != openfocus::gpu::cl::kSuccess)
            throw std::runtime_error("OpenCL set_kernel_arg failed");
    }
    void run1d(openfocus::gpu::cl::cl_kernel k, size_t n, size_t lsz = 128) {
        size_t g = ((n + lsz - 1) / lsz) * lsz;
        if (lib->api().enqueue_nd_range_kernel(q, k, 1, nullptr, &g, &lsz, 0, nullptr, nullptr) != openfocus::gpu::cl::kSuccess)
            throw std::runtime_error("OpenCL run1d failed");
    }
    void run3d16(openfocus::gpu::cl::cl_kernel k, size_t gx, size_t gy, size_t gz) {
        size_t l[3] = {16, 16, 1};
        size_t g[3] = {((gx + 15) / 16) * 16, ((gy + 15) / 16) * 16, gz};
        if (lib->api().enqueue_nd_range_kernel(q, k, 3, nullptr, g, l, 0, nullptr, nullptr) != openfocus::gpu::cl::kSuccess)
            throw std::runtime_error("OpenCL run3d16 failed");
    }
    void run_coop(openfocus::gpu::cl::cl_kernel k, int C4, int npix) {
        size_t l[2] = {(size_t)C4, 16};
        size_t g[2] = {((size_t)(npix + 15) / 16) * (size_t)C4, 16};
        auto err = lib->api().enqueue_nd_range_kernel(q, k, 2, nullptr, g, l, 0, nullptr, nullptr);
        if (err != openfocus::gpu::cl::kSuccess)
            throw std::runtime_error("OpenCL run_coop failed: " + std::to_string(err));
    }

    void dwconv(openfocus::gpu::cl::cl_mem in, const ClBuf& W, const ClBuf& B,
                openfocus::gpu::cl::cl_mem ln_w, openfocus::gpu::cl::cl_mem ln_b,
                openfocus::gpu::cl::cl_mem out, int Bc, int H, int Ww, int C, int Ks, int fuse_ln) {
        auto k = K["v4_dwconv_ln_tiled_h4"];
        int C4 = C / 4;
        set_arg(k, 0, in); set_arg(k, 1, W.mem); set_arg(k, 2, B.mem);
        set_arg(k, 3, ln_w); set_arg(k, 4, ln_b); set_arg(k, 5, out);
        set_arg(k, 6, Bc); set_arg(k, 7, H); set_arg(k, 8, Ww);
        set_arg(k, 9, C4); set_arg(k, 10, Ks); set_arg(k, 11, fuse_ln);
        size_t l[3] = {(size_t)C4, 16, 1};
        size_t g[3] = {(size_t)((Ww + 3) / 4) * (size_t)C4, (size_t)((H + 3) / 4) * 16, (size_t)Bc};
        if (lib->api().enqueue_nd_range_kernel(q, k, 3, nullptr, g, l, 0, nullptr, nullptr) != openfocus::gpu::cl::kSuccess)
            throw std::runtime_error("OpenCL dwconv failed");
    }

    void conv3x3(openfocus::gpu::cl::cl_mem in, const ClBuf& W, const ClBuf& B,
                 openfocus::gpu::cl::cl_mem ln_w, openfocus::gpu::cl::cl_mem ln_b,
                 openfocus::gpu::cl::cl_mem out, int Bc, int H, int Ww, int Ho, int Wo, int Ci, int Co, int stride, int fuse_mode) {
        auto k = K["v4_conv3x3_tiled_h4"];
        int Ci4 = Ci / 4, Co4 = Co / 4;
        set_arg(k, 0, in); set_arg(k, 1, W.mem); set_arg(k, 2, B.mem);
        set_arg(k, 3, ln_w); set_arg(k, 4, ln_b); set_arg(k, 5, out);
        set_arg(k, 6, Bc); set_arg(k, 7, H); set_arg(k, 8, Ww); set_arg(k, 9, Ho); set_arg(k, 10, Wo);
        set_arg(k, 11, Ci4); set_arg(k, 12, Co4); set_arg(k, 13, stride); set_arg(k, 14, fuse_mode);
        size_t l[3] = {(size_t)Co4, 16, 1};
        size_t g[3] = {(size_t)((Wo + 3) / 4) * (size_t)Co4, (size_t)((Ho + 3) / 4) * 16, (size_t)Bc};
        auto err = lib->api().enqueue_nd_range_kernel(q, k, 3, nullptr, g, l, 0, nullptr, nullptr);
        if (err != openfocus::gpu::cl::kSuccess)
            throw std::runtime_error("OpenCL conv3x3 failed: " + std::to_string(err));
    }

    void layernorm(openfocus::gpu::cl::cl_mem in, openfocus::gpu::cl::cl_mem res, const ClBuf& w, const ClBuf& b,
                   openfocus::gpu::cl::cl_mem gam, openfocus::gpu::cl::cl_mem out, int npix, int C, int mode) {
        auto k = K["v4_ln_coop_h4"];
        int C4 = C / 4;
        set_arg(k, 0, in); set_arg(k, 1, res); set_arg(k, 2, w.mem); set_arg(k, 3, b.mem);
        set_arg(k, 4, gam); set_arg(k, 5, out); set_arg(k, 6, npix); set_arg(k, 7, C4); set_arg(k, 8, mode);
        run_coop(k, C4, npix);
    }

    void gemm(openfocus::gpu::cl::cl_mem X, const ClBuf& W, openfocus::gpu::cl::cl_mem B,
              openfocus::gpu::cl::cl_mem res, openfocus::gpu::cl::cl_mem gam, openfocus::gpu::cl::cl_mem Y,
              int M, int Ci, int Co, int has_bias, int gelu, int res_mode) {
        int K4 = Ci / 4, N4 = Co / 4;
        if (N4 <= 4 && res_mode == 0) {
            auto k = K["v4_gemm_n4_h4"];
            set_arg(k, 0, X); set_arg(k, 1, W.mem); set_arg(k, 2, B); set_arg(k, 3, Y);
            set_arg(k, 4, M); set_arg(k, 5, K4); set_arg(k, 6, N4); set_arg(k, 7, has_bias); set_arg(k, 8, gelu);
            size_t l[2] = {4, 32};
            size_t g[2] = {((size_t)(M + 63) / 64) * 4, 32};
            auto err = lib->api().enqueue_nd_range_kernel(q, k, 2, nullptr, g, l, 0, nullptr, nullptr);
            if (err != openfocus::gpu::cl::kSuccess)
                throw std::runtime_error("OpenCL gemm_n4 failed: " + std::to_string(err));
            return;
        }
        auto k = K["v4_gemm_h4"];
        set_arg(k, 0, X); set_arg(k, 1, W.mem); set_arg(k, 2, B);
        set_arg(k, 3, res); set_arg(k, 4, gam); set_arg(k, 5, Y);
        set_arg(k, 6, M); set_arg(k, 7, K4); set_arg(k, 8, N4);
        set_arg(k, 9, has_bias); set_arg(k, 10, gelu); set_arg(k, 11, res_mode);
        size_t l[2] = {8, 16};
        size_t g[2] = {((size_t)(M + 63) / 64) * 8, ((size_t)(N4 + 7) / 8) * 16};
        auto err = lib->api().enqueue_nd_range_kernel(q, k, 2, nullptr, g, l, 0, nullptr, nullptr);
        if (err != openfocus::gpu::cl::kSuccess)
            throw std::runtime_error("OpenCL gemm failed: " + std::to_string(err));
    }

    void convnext(openfocus::gpu::cl::cl_mem in, int Bc, int H, int Ww, const ClConvNeXtW& b,
                  openfocus::gpu::cl::cl_mem out, openfocus::gpu::cl::cl_mem tmp1, openfocus::gpu::cl::cl_mem tmp2) {
        int np = Bc * H * Ww;
        dwconv(in, b.dw_w, b.dw_b, b.norm_w.mem, b.norm_b.mem, tmp1, Bc, H, Ww, b.C, b.K, 1);
        gemm(tmp1, b.pw1_w, b.pw1_b.mem, dummy_buf.mem, dummy_buf.mem, tmp2, np, b.C, b.C * 2, 1, 1, 0);
        gemm(tmp2, b.pw2_w, b.pw2_b.mem, in, b.gamma.mem, out, np, b.C * 2, b.C, 1, 0, 2);
    }

    void bilinear(openfocus::gpu::cl::cl_mem in, openfocus::gpu::cl::cl_mem skip, openfocus::gpu::cl::cl_mem out,
                  int Bc, int sh, int sw, int dh, int dw, int C, int has_skip) {
        auto k = K["v4_bilinear_h4"];
        int C4 = C / 4;
        set_arg(k, 0, in); set_arg(k, 1, skip); set_arg(k, 2, out);
        set_arg(k, 3, Bc); set_arg(k, 4, sh); set_arg(k, 5, sw); set_arg(k, 6, dh); set_arg(k, 7, dw);
        set_arg(k, 8, C4); set_arg(k, 9, has_skip);
        run1d(k, (size_t)Bc * dh * dw * C4, 256);
    }

    void ensure_ws(int N, int H, int Ww, int BcMax, bool cache_e1, bool cache_e2_f4) {
        if (ws.N == N && ws.H == H && ws.Ww == Ww && ws.BcMax == BcMax
            && ws.cache_e1 == cache_e1 && ws.cache_e2_f4 == cache_e2_f4) return;
        ws = Workspace{};
        Workspace next;
        next.N = N; next.H = H; next.Ww = Ww; next.BcMax = BcMax;
        next.cache_e1 = cache_e1; next.cache_e2_f4 = cache_e2_f4;
        const int H2 = (H + 1) / 2, W2 = (Ww + 1) / 2;
        const int H4 = (H2 + 1) / 2, W4 = (W2 + 1) / 2;
        const int H8 = (H4 + 1) / 2, W8 = (W4 + 1) / 2;
        const int H16 = (H8 + 1) / 2, W16 = (W8 + 1) / 2;
        const int np1 = H * Ww, np2 = H2 * W2, np4 = H4 * W4, np8 = H8 * W8, np16 = H16 * W16;

        next.d_luma = make_rw_f32((size_t)BcMax * np1);
        next.d_e1 = make_rw_f16((size_t)BcMax * np1 * 16);
        next.d_e1_t = make_rw_f16((size_t)BcMax * np1 * 16);
        next.d_e2_t1 = make_rw_f16((size_t)BcMax * np2 * 32);
        next.d_e2_t2 = make_rw_f16((size_t)BcMax * np2 * 32);
        next.d_e2_hid = make_rw_f16((size_t)BcMax * np2 * 64);
        next.d_e4_t1 = make_rw_f16((size_t)BcMax * np4 * 48);
        next.d_e4_t2 = make_rw_f16((size_t)BcMax * np4 * 48);
        next.d_e4_t3 = make_rw_f16((size_t)BcMax * np4 * 48);
        next.d_e4_hid = make_rw_f16((size_t)BcMax * np4 * 96);
        next.d_pms_d = make_rw_f16((size_t)BcMax * np8 * 24);
        next.d_pms_b = make_rw_f16((size_t)BcMax * np8 * 24);
        next.d_pms_t1 = make_rw_f16((size_t)BcMax * np8 * 24);
        next.d_pms_t2 = make_rw_f16((size_t)BcMax * np8 * 48);
        next.d_pms_up = make_rw_f16((size_t)BcMax * np4 * 24);
        next.d_fn = make_rw_f16((size_t)BcMax * np4 * 48);
        next.d_qraw = make_rw_f16((size_t)BcMax * np4 * 4);
        next.d_vraw = make_rw_f16((size_t)BcMax * np4 * 48);

        next.d_hmax = make_rw_f32((size_t)np2 * 32);
        next.d_hsum = make_rw_f32((size_t)np2 * 32);
        next.d_cmax = make_rw_f32((size_t)np4 * 48);
        next.d_csum = make_rw_f32((size_t)np4 * 48);
        next.d_csumsq = make_rw_f32((size_t)np4 * 48);
        next.d_cpeak = make_rw_f32((size_t)np4 * 4);
        next.d_cmass = make_rw_f32((size_t)np4 * 4);
        next.d_cpnum = make_rw_f32((size_t)np4 * 192);
        next.d_cmean = make_rw_f32((size_t)np4 * 48);
        next.d_cstd = make_rw_f32((size_t)np4 * 48);
        next.d_protos = make_rw_f16((size_t)np4 * 192);
        next.d_sucat = make_rw_f16((size_t)np4 * 336);

        next.d_s4a = make_rw_f16(np4 * 48); next.d_s4 = make_rw_f16(np4 * 48);
        next.d_s8a = make_rw_f16(np8 * 48); next.d_s8 = make_rw_f16(np8 * 48); next.d_s8t = make_rw_f16(np8 * 48); next.d_s8h = make_rw_f16(np8 * 96);
        next.d_s16a = make_rw_f16(np16 * 48); next.d_s16 = make_rw_f16(np16 * 48); next.d_s16t = make_rw_f16(np16 * 48); next.d_s16h = make_rw_f16(np16 * 96);
        next.d_u8 = make_rw_f16(np8 * 48); next.d_u4 = make_rw_f16(np4 * 48);
        next.d_ref = make_rw_f16(np4 * 48); next.d_pdelta = make_rw_f16(np4 * 192);
        next.d_pk = make_rw_f16(np4 * 192); next.d_pv = make_rw_f16(np4 * 192);

        next.d_cat4 = make_rw_f16((size_t)BcMax * np4 * 288);
        next.d_f4u = make_rw_f16((size_t)BcMax * np4 * 48);
        next.d_f4r = make_rw_f16((size_t)BcMax * np4 * 48);
        next.d_m16a = make_rw_f16((size_t)BcMax * np16 * 24);
        next.d_m16 = make_rw_f16((size_t)BcMax * np16 * 24);
        next.d_m16t1 = make_rw_f16((size_t)BcMax * np16 * 24);
        next.d_m16t2 = make_rw_f16((size_t)BcMax * np16 * 48);
        next.d_mu8 = make_rw_f16((size_t)BcMax * np8 * 24);
        next.d_hccat = make_rw_f16((size_t)BcMax * np2 * 96);
        next.d_e2u = make_rw_f16((size_t)BcMax * np2 * 32);
        next.d_e2r = make_rw_f16((size_t)BcMax * np2 * 32);
        next.d_up2p = make_rw_f16((size_t)BcMax * np4 * 32);
        next.d_u2 = make_rw_f16((size_t)BcMax * np2 * 32);
        next.d_d2 = make_rw_f16((size_t)BcMax * np2 * 32);
        next.d_up1p = make_rw_f16((size_t)BcMax * np2 * 16);
        next.d_u1 = make_rw_f16((size_t)BcMax * np1 * 16);
        next.d_log = make_rw_f32((size_t)BcMax * np1);

        const int nchunks = (N + BcMax - 1) / BcMax;
        if (cache_e1) {
            next.e1_cache.resize(nchunks);
            for (int ci = 0; ci < nchunks; ++ci) {
                int bc = std::min(BcMax, N - ci * BcMax);
                next.e1_cache[ci] = make_rw_f16((size_t)bc * np1 * 16);
            }
        }
        if (cache_e2_f4) {
            next.e2_cache.resize(nchunks); next.f4_cache.resize(nchunks);
            for (int ci = 0; ci < nchunks; ++ci) {
                int bc = std::min(BcMax, N - ci * BcMax);
                next.e2_cache[ci] = make_rw_f16((size_t)bc * np2 * 32);
                next.f4_cache[ci] = make_rw_f16((size_t)bc * np4 * 48);
            }
        } else {
            next.d_e2_cur = make_rw_f16((size_t)BcMax * np2 * 32);
            next.d_f4_cur = make_rw_f16((size_t)BcMax * np4 * 48);
        }
        ws = std::move(next);
    }

    void run_logits(const float* input_nhw, int N, int H, int Ww, float* logits_nhw) {
        const int H2 = (H + 1) / 2, W2 = (Ww + 1) / 2;
        const int H4 = (H2 + 1) / 2, W4 = (W2 + 1) / 2;
        const int H8 = (H4 + 1) / 2, W8 = (W4 + 1) / 2;
        const int H16 = (H8 + 1) / 2, W16 = (W8 + 1) / 2;
        const int np1 = H * Ww, np2 = H2 * W2, np4 = H4 * W4;

        int pref_chunk = (np1 <= 512 * 512) ? 8 : ((np1 <= 1024 * 1024) ? 4 : ((np1 <= 2500000) ? 2 : 1));
        const int BcMax = std::min(N, std::max(1, pref_chunk));

        size_t e1_bytes = (size_t)N * np1 * 16 * 2;
        size_t e24_bytes = (size_t)N * ((size_t)np2 * 32 * 2 + (size_t)np4 * 48 * 2);
        size_t vram = ctx->device_info().global_mem_bytes;
        bool cache_e1 = (e1_bytes <= 256ULL * 1024 * 1024) && (e1_bytes + e24_bytes < vram / 3);
        bool cache_e2_f4 = (e24_bytes <= 1024ULL * 1024 * 1024) && (e24_bytes < vram / 3);
        ensure_ws(N, H, Ww, BcMax, cache_e1, cache_e2_f4);
        const int nchunks = (N + BcMax - 1) / BcMax;

        auto encode_chunk = [&](int s, int bc, openfocus::gpu::cl::cl_mem out_e1,
                                openfocus::gpu::cl::cl_mem out_e2, openfocus::gpu::cl::cl_mem out_f4) {
            ctx->write_buffer(ws.d_luma.mem, input_nhw + (size_t)s * np1, (size_t)bc * np1 * sizeof(float), 0, false);
            {
                auto k = K["v4_detail2_conv3x3_h4"];
                set_arg(k, 0, ws.d_luma.mem); set_arg(k, 1, e1_c0_w.mem); set_arg(k, 2, e1_c0_b.mem);
                set_arg(k, 3, out_e1); set_arg(k, 4, bc); set_arg(k, 5, H); set_arg(k, 6, Ww);
                run3d16(k, Ww, H, bc);
            }
            dwconv(out_e1, e1_dw_w, e1_dw_b, dummy_buf.mem, dummy_buf.mem, ws.d_e1_t.mem, bc, H, Ww, 16, 3, 0);
            gemm(ws.d_e1_t.mem, e1_pw_w, e1_pw_b.mem, dummy_buf.mem, dummy_buf.mem, out_e1, bc * np1, 16, 16, 1, 1, 0);
            if (!out_e2) return;
            conv3x3(out_e1, e2_c0_w, e2_c0_b, e2_ln_w.mem, e2_ln_b.mem, ws.d_e2_t1.mem, bc, H, Ww, H2, W2, 16, 32, 2, 2);
            convnext(ws.d_e2_t1.mem, bc, H2, W2, e2_blk, out_e2, ws.d_e2_t2.mem, ws.d_e2_hid.mem);
            conv3x3(out_e2, e4_c0_w, e4_c0_b, e4_ln_w.mem, e4_ln_b.mem, ws.d_e4_t1.mem, bc, H2, W2, H4, W4, 32, 48, 2, 2);
            convnext(ws.d_e4_t1.mem, bc, H4, W4, e4_blk, ws.d_e4_t2.mem, ws.d_e4_t3.mem, ws.d_e4_hid.mem);
            conv3x3(ws.d_e4_t2.mem, pms_d0_w, pms_d0_b, pms_ln_w.mem, pms_ln_b.mem, ws.d_pms_d.mem, bc, H4, W4, H8, W8, 48, 24, 2, 2);
            convnext(ws.d_pms_d.mem, bc, H8, W8, pms_blk, ws.d_pms_b.mem, ws.d_pms_t1.mem, ws.d_pms_t2.mem);
            bilinear(ws.d_pms_b.mem, dummy_buf.mem, ws.d_pms_up.mem, bc, H8, W8, H4, W4, 24, 0);
            gemm(ws.d_pms_up.mem, pms_proj_w, pms_proj_b.mem, ws.d_e4_t2.mem, pms_gamma.mem, out_f4, bc * np4, 24, 48, 1, 0, 2);
        };

        for (int ci = 0; ci < nchunks; ++ci) {
            int s = ci * BcMax, bc = std::min(BcMax, N - s);
            auto e1m = cache_e1 ? ws.e1_cache[ci].mem : ws.d_e1.mem;
            auto e2m = cache_e2_f4 ? ws.e2_cache[ci].mem : ws.d_e2_cur.mem;
            auto f4m = cache_e2_f4 ? ws.f4_cache[ci].mem : ws.d_f4_cur.mem;
            encode_chunk(s, bc, e1m, e2m, f4m);
            int first = (ci == 0 ? 1 : 0);
            {
                auto k = K["v4_hc_accum_b_h4"]; int e4 = np2 * 8;
                set_arg(k, 0, e2m); set_arg(k, 1, ws.d_hmax.mem); set_arg(k, 2, ws.d_hsum.mem);
                set_arg(k, 3, bc); set_arg(k, 4, e4); set_arg(k, 5, first);
                run1d(k, e4, 256);
            }
            {
                auto k = K["v4_cl_stats_b_h4"]; int e4 = np4 * 12;
                set_arg(k, 0, f4m); set_arg(k, 1, ws.d_cmax.mem); set_arg(k, 2, ws.d_csum.mem);
                set_arg(k, 3, ws.d_csumsq.mem); set_arg(k, 4, bc); set_arg(k, 5, e4); set_arg(k, 6, first);
                run1d(k, e4, 256);
            }
            layernorm(f4m, dummy_buf.mem, cl_in_w, cl_in_b, dummy_buf.mem, ws.d_fn.mem, bc * np4, 48, 0);
            gemm(ws.d_fn.mem, cl_sq_w, dummy_buf.mem, dummy_buf.mem, dummy_buf.mem, ws.d_qraw.mem, bc * np4, 48, 4, 0, 0, 0);
            gemm(ws.d_fn.mem, cl_sv_w, dummy_buf.mem, dummy_buf.mem, dummy_buf.mem, ws.d_vraw.mem, bc * np4, 48, 48, 0, 0, 0);
            {
                auto k = K["v4_cl_proto_b_h4"];
                set_arg(k, 0, ws.d_qraw.mem); set_arg(k, 1, ws.d_vraw.mem);
                set_arg(k, 2, ws.d_cpeak.mem); set_arg(k, 3, ws.d_cmass.mem); set_arg(k, 4, ws.d_cpnum.mem);
                set_arg(k, 5, bc); set_arg(k, 6, np4); set_arg(k, 7, first);
                run_coop(k, 12, np4);
            }
        }

        float invN = 1.0f / (float)N;
        {
            auto k = K["v4_scale_f4"]; int e4 = np2 * 8;
            set_arg(k, 0, ws.d_hsum.mem); set_arg(k, 1, e4); set_arg(k, 2, invN);
            run1d(k, e4, 256);
        }
        {
            auto k = K["v4_finalize_summaries_h4"];
            set_arg(k, 0, ws.d_cmax.mem); set_arg(k, 1, ws.d_csum.mem); set_arg(k, 2, ws.d_csumsq.mem);
            set_arg(k, 3, ws.d_cmass.mem); set_arg(k, 4, ws.d_cpnum.mem);
            set_arg(k, 5, ws.d_cmean.mem); set_arg(k, 6, ws.d_cstd.mem); set_arg(k, 7, ws.d_protos.mem); set_arg(k, 8, ws.d_sucat.mem);
            set_arg(k, 9, np4); set_arg(k, 10, invN);
            run_coop(k, 12, np4);
        }
        gemm(ws.d_sucat.mem, su_in_w, su_in_b.mem, dummy_buf.mem, dummy_buf.mem, ws.d_s4a.mem, np4, 336, 48, 1, 0, 0);
        convnext(ws.d_s4a.mem, 1, H4, W4, su_iblk, ws.d_s4.mem, ws.d_e4_t1.mem, ws.d_e4_hid.mem);
        conv3x3(ws.d_s4.mem, su_d8_w, su_d8_b, su_d8_ln_w.mem, su_d8_ln_b.mem, ws.d_s8a.mem, 1, H4, W4, H8, W8, 48, 48, 2, 2);
        convnext(ws.d_s8a.mem, 1, H8, W8, su_d8_blk, ws.d_s8.mem, ws.d_s8t.mem, ws.d_s8h.mem);
        conv3x3(ws.d_s8.mem, su_d16_w, su_d16_b, su_d16_ln_w.mem, su_d16_ln_b.mem, ws.d_s16a.mem, 1, H8, W8, H16, W16, 48, 48, 2, 2);
        convnext(ws.d_s16a.mem, 1, H16, W16, su_d16_blk, ws.d_s16.mem, ws.d_s16t.mem, ws.d_s16h.mem);
        bilinear(ws.d_s16.mem, ws.d_s8.mem, ws.d_s8t.mem, 1, H16, W16, H8, W8, 48, 1);
        conv3x3(ws.d_s8t.mem, su_u8_w, su_u8_b, dummy_buf.mem, dummy_buf.mem, ws.d_u8.mem, 1, H8, W8, H8, W8, 48, 48, 1, 1);
        bilinear(ws.d_u8.mem, ws.d_s4.mem, ws.d_e4_t1.mem, 1, H8, W8, H4, W4, 48, 1);
        conv3x3(ws.d_e4_t1.mem, su_u4_w, su_u4_b, dummy_buf.mem, dummy_buf.mem, ws.d_u4.mem, 1, H4, W4, H4, W4, 48, 48, 1, 1);

        gemm(ws.d_u4.mem, su_ref_w, su_ref_b.mem, dummy_buf.mem, dummy_buf.mem, ws.d_ref.mem, np4, 48, 48, 1, 0, 0);
        gemm(ws.d_u4.mem, su_pdelta_w, su_pdelta_b.mem, ws.d_protos.mem, dummy_buf.mem, ws.d_pdelta.mem, np4, 48, 192, 1, 0, 1);
        gemm(ws.d_pdelta.mem, su_pk_w, dummy_buf.mem, dummy_buf.mem, dummy_buf.mem, ws.d_pk.mem, np4 * 4, 48, 48, 0, 0, 0);
        gemm(ws.d_pdelta.mem, su_pv_w, dummy_buf.mem, dummy_buf.mem, dummy_buf.mem, ws.d_pv.mem, np4 * 4, 48, 48, 0, 0, 0);

        for (int ci = 0; ci < nchunks; ++ci) {
            int s = ci * BcMax, bc = std::min(BcMax, N - s);
            openfocus::gpu::cl::cl_mem e1m, e2m, f4m;
            if (cache_e1 && cache_e2_f4) {
                e1m = ws.e1_cache[ci].mem; e2m = ws.e2_cache[ci].mem; f4m = ws.f4_cache[ci].mem;
            } else if (cache_e2_f4) {
                encode_chunk(s, bc, ws.d_e1.mem, nullptr, nullptr);
                e1m = ws.d_e1.mem; e2m = ws.e2_cache[ci].mem; f4m = ws.f4_cache[ci].mem;
            } else {
                encode_chunk(s, bc, ws.d_e1.mem, ws.d_e2_cur.mem, ws.d_f4_cur.mem);
                e1m = ws.d_e1.mem; e2m = ws.d_e2_cur.mem; f4m = ws.d_f4_cur.mem;
            }
            layernorm(f4m, dummy_buf.mem, cl_out_w, cl_out_b, dummy_buf.mem, ws.d_fn.mem, bc * np4, 48, 0);
            gemm(ws.d_fn.mem, cl_lq_w, dummy_buf.mem, dummy_buf.mem, dummy_buf.mem, ws.d_vraw.mem, bc * np4, 48, 48, 0, 0, 0);
            {
                auto k = K["v4_cl_attn_cat_b_h4"];
                set_arg(k, 0, f4m); set_arg(k, 1, ws.d_vraw.mem); set_arg(k, 2, ws.d_cmax.mem); set_arg(k, 3, ws.d_cmean.mem);
                set_arg(k, 4, ws.d_cstd.mem); set_arg(k, 5, ws.d_ref.mem); set_arg(k, 6, ws.d_pk.mem); set_arg(k, 7, ws.d_pv.mem);
                set_arg(k, 8, ws.d_cat4.mem); set_arg(k, 9, bc); set_arg(k, 10, np4);
                run_coop(k, 12, bc * np4);
            }
            gemm(ws.d_cat4.mem, cl_fp_w, cl_fp_b.mem, dummy_buf.mem, dummy_buf.mem, ws.d_e4_t1.mem, bc * np4, 288, 48, 1, 0, 0);
            layernorm(ws.d_e4_t1.mem, f4m, cl_fp_ln_w, cl_fp_ln_b, cl_gamma.mem, ws.d_f4u.mem, bc * np4, 48, 2);

            conv3x3(ws.d_f4u.mem, ms_d8_w, ms_d8_b, ms_d8_ln_w.mem, ms_d8_ln_b.mem, ws.d_pms_d.mem, bc, H4, W4, H8, W8, 48, 24, 2, 2);
            convnext(ws.d_pms_d.mem, bc, H8, W8, ms_d8_blk, ws.d_pms_b.mem, ws.d_pms_t1.mem, ws.d_pms_t2.mem);
            conv3x3(ws.d_pms_b.mem, ms_d16_w, ms_d16_b, ms_d16_ln_w.mem, ms_d16_ln_b.mem, ws.d_m16a.mem, bc, H8, W8, H16, W16, 24, 24, 2, 2);
            convnext(ws.d_m16a.mem, bc, H16, W16, ms_d16_blk, ws.d_m16.mem, ws.d_m16t1.mem, ws.d_m16t2.mem);
            bilinear(ws.d_m16.mem, ws.d_pms_b.mem, ws.d_pms_t1.mem, bc, H16, W16, H8, W8, 24, 1);
            conv3x3(ws.d_pms_t1.mem, ms_u8_w, ms_u8_b, dummy_buf.mem, dummy_buf.mem, ws.d_mu8.mem, bc, H8, W8, H8, W8, 24, 24, 1, 1);
            bilinear(ws.d_mu8.mem, dummy_buf.mem, ws.d_pms_up.mem, bc, H8, W8, H4, W4, 24, 0);
            gemm(ws.d_pms_up.mem, ms_out_w, ms_out_b.mem, ws.d_f4u.mem, cl_gamma_ms.mem, ws.d_e4_t2.mem, bc * np4, 24, 48, 1, 0, 2);
            convnext(ws.d_e4_t2.mem, bc, H4, W4, cl_ref, ws.d_f4r.mem, ws.d_e4_t3.mem, ws.d_e4_hid.mem);

            {
                auto k = K["v4_hc_cat_b_h4"];
                set_arg(k, 0, e2m); set_arg(k, 1, ws.d_hmax.mem); set_arg(k, 2, ws.d_hsum.mem);
                set_arg(k, 3, ws.d_hccat.mem); set_arg(k, 4, bc); set_arg(k, 5, np2);
                run_coop(k, 8, bc * np2);
            }
            gemm(ws.d_hccat.mem, hc_fp_w, hc_fp_b.mem, dummy_buf.mem, dummy_buf.mem, ws.d_e2_t1.mem, bc * np2, 96, 32, 1, 0, 0);
            layernorm(ws.d_e2_t1.mem, e2m, hc_ln_w, hc_ln_b, hc_gamma.mem, ws.d_e2u.mem, bc * np2, 32, 2);
            convnext(ws.d_e2u.mem, bc, H2, W2, hc_ref, ws.d_e2r.mem, ws.d_e2_t2.mem, ws.d_e2_hid.mem);

            gemm(ws.d_f4r.mem, up2_w, up2_b.mem, dummy_buf.mem, dummy_buf.mem, ws.d_up2p.mem, bc * np4, 48, 32, 1, 0, 0);
            bilinear(ws.d_up2p.mem, ws.d_e2r.mem, ws.d_u2.mem, bc, H4, W4, H2, W2, 32, 1);
            dwconv(ws.d_u2.mem, dec2_dw_w, dec2_dw_b, dummy_buf.mem, dummy_buf.mem, ws.d_e2_t1.mem, bc, H2, W2, 32, 3, 0);
            gemm(ws.d_e2_t1.mem, dec2_pw_w, dec2_pw_b.mem, ws.d_u2.mem, dummy_buf.mem, ws.d_d2.mem, bc * np2, 32, 32, 1, 1, 1);
            gemm(ws.d_d2.mem, up1_w, up1_b.mem, dummy_buf.mem, dummy_buf.mem, ws.d_up1p.mem, bc * np2, 32, 16, 1, 0, 0);
            bilinear(ws.d_up1p.mem, e1m, ws.d_u1.mem, bc, H2, W2, H, Ww, 16, 1);
            {
                auto k = K["v4_head02_fused_h4"];
                set_arg(k, 0, ws.d_u1.mem); set_arg(k, 1, head0_w.mem); set_arg(k, 2, head0_b.mem);
                set_arg(k, 3, head2_w.mem); set_arg(k, 4, head2_b.mem); set_arg(k, 5, ws.d_log.mem);
                set_arg(k, 6, bc); set_arg(k, 7, H); set_arg(k, 8, Ww);
                size_t l[3] = {4, 16, 1};
                size_t g[3] = {(size_t)((Ww + 3) / 4) * 4, (size_t)((H + 3) / 4) * 16, (size_t)bc};
                if (lib->api().enqueue_nd_range_kernel(q, k, 3, nullptr, g, l, 0, nullptr, nullptr) != openfocus::gpu::cl::kSuccess)
                    throw std::runtime_error("OpenCL head02 failed");
            }
            ctx->read_buffer(ws.d_log.mem, logits_nhw + (size_t)s * np1, (size_t)bc * np1 * sizeof(float), 0, true);
        }
        ctx->finish();
    }

    void release_workspace() { ws = Workspace{}; }
};

// ============================================================================
// Portable Multi-Threaded C++17 CPU Backend for StackMFF V4 (Zero ORT/PyTorch!)
// ============================================================================

inline float cpu_gelu(float x) {
    return 0.5f * x * (1.0f + std::erff(x * 0.7071067811865475244f));
}

struct CpuConvNeXt {
    int C = 0, K = 0;
    std::vector<float> dw_w, dw_b, norm_w, norm_b, pw1_w, pw1_b, pw2_w, pw2_b, gamma;
};

struct V4CpuWeights {
    FileKey key;
    std::vector<float> e1_c0_w, e1_c0_b, e1_dw_w, e1_dw_b, e1_pw_w, e1_pw_b;
    std::vector<float> e2_c0_w, e2_c0_b, e2_ln_w, e2_ln_b; CpuConvNeXt e2_blk;
    std::vector<float> e4_c0_w, e4_c0_b, e4_ln_w, e4_ln_b; CpuConvNeXt e4_blk;
    std::vector<float> pms_d0_w, pms_d0_b, pms_ln_w, pms_ln_b; CpuConvNeXt pms_blk;
    std::vector<float> pms_proj_w, pms_proj_b, pms_gamma;
    std::vector<float> hc_fp_w, hc_fp_b, hc_ln_w, hc_ln_b, hc_gamma; CpuConvNeXt hc_ref;
    std::vector<float> cl_in_w, cl_in_b, cl_sq_w, cl_sv_w;
    std::vector<float> su_in_w, su_in_b; CpuConvNeXt su_iblk;
    std::vector<float> su_d8_w, su_d8_b, su_d8_ln_w, su_d8_ln_b; CpuConvNeXt su_d8_blk;
    std::vector<float> su_d16_w, su_d16_b, su_d16_ln_w, su_d16_ln_b; CpuConvNeXt su_d16_blk;
    std::vector<float> su_u8_w, su_u8_b, su_u4_w, su_u4_b;
    std::vector<float> su_ref_w, su_ref_b, su_pdelta_w, su_pdelta_b, su_pk_w, su_pv_w;
    std::vector<float> cl_out_w, cl_out_b, cl_lq_w, cl_fp_w, cl_fp_b, cl_fp_ln_w, cl_fp_ln_b, cl_gamma;
    std::vector<float> ms_d8_w, ms_d8_b, ms_d8_ln_w, ms_d8_ln_b; CpuConvNeXt ms_d8_blk;
    std::vector<float> ms_d16_w, ms_d16_b, ms_d16_ln_w, ms_d16_ln_b; CpuConvNeXt ms_d16_blk;
    std::vector<float> ms_u8_w, ms_u8_b, ms_out_w, ms_out_b, cl_gamma_ms; CpuConvNeXt cl_ref;
    std::vector<float> up2_w, up2_b, dec2_dw_w, dec2_dw_b, dec2_pw_w, dec2_pw_b;
    std::vector<float> up1_w, up1_b, head0_w, head0_b, head2_w, head2_b;
};

V4CpuWeights load_v4_cpu_weights(const std::string& onnx_path) {
    auto M = openfocus::onnx_mini::load_onnx_f32_initializers(onnx_path);
    auto get = [&](const std::string& k) -> const TensorF32& { return M.at(k); };
    auto load_cnx = [&](const std::string& p, int C, int Ks) {
        CpuConvNeXt w; w.C = C; w.K = Ks;
        w.dw_w = pack_dw_w(get(p + ".dw.weight")); w.dw_b = get(p + ".dw.bias").data;
        w.norm_w = get(p + ".norm.weight").data;   w.norm_b = get(p + ".norm.bias").data;
        w.pw1_w = pack_conv_w(get(p + ".pw1.weight")); w.pw1_b = get(p + ".pw1.bias").data;
        w.pw2_w = pack_conv_w(get(p + ".pw2.weight")); w.pw2_b = get(p + ".pw2.bias").data;
        w.gamma = get(p + ".gamma").data;
        return w;
    };
    V4CpuWeights w;
    w.key = make_file_key(onnx_path);
    w.e1_c0_w = pack_conv_w(get("net.enc1.0.weight")); w.e1_c0_b = get("net.enc1.0.bias").data;
    w.e1_dw_w = pack_dw_w(get("net.enc1.2.weight"));   w.e1_dw_b = get("net.enc1.2.bias").data;
    w.e1_pw_w = pack_conv_w(get("net.enc1.3.weight")); w.e1_pw_b = get("net.enc1.3.bias").data;
    w.e2_c0_w = pack_conv_w(get("net.enc2.0.weight")); w.e2_c0_b = get("net.enc2.0.bias").data;
    w.e2_ln_w = get("net.enc2.1.weight").data;         w.e2_ln_b = get("net.enc2.1.bias").data;
    w.e2_blk = load_cnx("net.enc2.3", 32, 5);
    w.e4_c0_w = pack_conv_w(get("net.enc4.0.weight")); w.e4_c0_b = get("net.enc4.0.bias").data;
    w.e4_ln_w = get("net.enc4.1.weight").data;         w.e4_ln_b = get("net.enc4.1.bias").data;
    w.e4_blk = load_cnx("net.enc4.3", 48, 7);
    w.pms_d0_w = pack_conv_w(get("net.enc4.4.down.0.weight")); w.pms_d0_b = get("net.enc4.4.down.0.bias").data;
    w.pms_ln_w = get("net.enc4.4.down.1.weight").data;         w.pms_ln_b = get("net.enc4.4.down.1.bias").data;
    w.pms_blk = load_cnx("net.enc4.4.down.3", 24, 7);
    w.pms_proj_w = pack_conv_w(get("net.enc4.4.proj.weight")); w.pms_proj_b = get("net.enc4.4.proj.bias").data;
    w.pms_gamma = get("net.enc4.4.gamma").data;
    w.hc_fp_w = pack_conv_w(get("net.half_cross_blk.fuse_proj.0.weight")); w.hc_fp_b = get("net.half_cross_blk.fuse_proj.0.bias").data;
    w.hc_ln_w = get("net.half_cross_blk.fuse_proj.1.weight").data;         w.hc_ln_b = get("net.half_cross_blk.fuse_proj.1.bias").data;
    w.hc_gamma = get("net.half_cross_blk.gamma").data;
    w.hc_ref = load_cnx("net.half_cross_blk.refine", 32, 5);
    w.cl_in_w = get("net.cross_layers.0.in_norm.weight").data; w.cl_in_b = get("net.cross_layers.0.in_norm.bias").data;
    w.cl_sq_w = pack_conv_w(get("net.cross_layers.0.summary_q.weight"));
    w.cl_sv_w = pack_conv_w(get("net.cross_layers.0.summary_v.weight"));
    w.su_in_w = pack_conv_w(get("net.cross_layers.0.summary_unet.in_proj.weight")); w.su_in_b = get("net.cross_layers.0.summary_unet.in_proj.bias").data;
    w.su_iblk = load_cnx("net.cross_layers.0.summary_unet.in_block", 48, 7);
    w.su_d8_w = pack_conv_w(get("net.cross_layers.0.summary_unet.down8.0.weight")); w.su_d8_b = get("net.cross_layers.0.summary_unet.down8.0.bias").data;
    w.su_d8_ln_w = get("net.cross_layers.0.summary_unet.down8.1.weight").data;      w.su_d8_ln_b = get("net.cross_layers.0.summary_unet.down8.1.bias").data;
    w.su_d8_blk = load_cnx("net.cross_layers.0.summary_unet.down8.3", 48, 7);
    w.su_d16_w = pack_conv_w(get("net.cross_layers.0.summary_unet.down16.0.weight")); w.su_d16_b = get("net.cross_layers.0.summary_unet.down16.0.bias").data;
    w.su_d16_ln_w = get("net.cross_layers.0.summary_unet.down16.1.weight").data;      w.su_d16_ln_b = get("net.cross_layers.0.summary_unet.down16.1.bias").data;
    w.su_d16_blk = load_cnx("net.cross_layers.0.summary_unet.down16.3", 48, 7);
    w.su_u8_w = pack_conv_w(get("net.cross_layers.0.summary_unet.up8.0.weight")); w.su_u8_b = get("net.cross_layers.0.summary_unet.up8.0.bias").data;
    w.su_u4_w = pack_conv_w(get("net.cross_layers.0.summary_unet.up4.0.weight")); w.su_u4_b = get("net.cross_layers.0.summary_unet.up4.0.bias").data;
    w.su_ref_w = pack_conv_w(get("net.cross_layers.0.summary_unet.ref_out.weight")); w.su_ref_b = get("net.cross_layers.0.summary_unet.ref_out.bias").data;
    w.su_pdelta_w = pack_conv_w(get("net.cross_layers.0.summary_unet.proto_delta.weight")); w.su_pdelta_b = get("net.cross_layers.0.summary_unet.proto_delta.bias").data;
    w.su_pk_w = pack_conv_w(get("net.cross_layers.0.summary_unet.proto_k.weight"));
    w.su_pv_w = pack_conv_w(get("net.cross_layers.0.summary_unet.proto_v.weight"));
    w.cl_out_w = get("net.cross_layers.0.out_norm.weight").data; w.cl_out_b = get("net.cross_layers.0.out_norm.bias").data;
    w.cl_lq_w = pack_conv_w(get("net.cross_layers.0.layer_q.weight"));
    w.cl_fp_w = pack_conv_w(get("net.cross_layers.0.fuse_proj.0.weight")); w.cl_fp_b = get("net.cross_layers.0.fuse_proj.0.bias").data;
    w.cl_fp_ln_w = get("net.cross_layers.0.fuse_proj.1.weight").data;      w.cl_fp_ln_b = get("net.cross_layers.0.fuse_proj.1.bias").data;
    w.cl_gamma = get("net.cross_layers.0.gamma").data;
    w.ms_d8_w = pack_conv_w(get("net.cross_layers.0.ms_down8.0.weight")); w.ms_d8_b = get("net.cross_layers.0.ms_down8.0.bias").data;
    w.ms_d8_ln_w = get("net.cross_layers.0.ms_down8.1.weight").data;      w.ms_d8_ln_b = get("net.cross_layers.0.ms_down8.1.bias").data;
    w.ms_d8_blk = load_cnx("net.cross_layers.0.ms_down8.3", 24, 7);
    w.ms_d16_w = pack_conv_w(get("net.cross_layers.0.ms_down16.0.weight")); w.ms_d16_b = get("net.cross_layers.0.ms_down16.0.bias").data;
    w.ms_d16_ln_w = get("net.cross_layers.0.ms_down16.1.weight").data;      w.ms_d16_ln_b = get("net.cross_layers.0.ms_down16.1.bias").data;
    w.ms_d16_blk = load_cnx("net.cross_layers.0.ms_down16.3", 24, 5);
    w.ms_u8_w = pack_conv_w(get("net.cross_layers.0.ms_up8.0.weight")); w.ms_u8_b = get("net.cross_layers.0.ms_up8.0.bias").data;
    w.ms_out_w = pack_conv_w(get("net.cross_layers.0.ms_out.weight")); w.ms_out_b = get("net.cross_layers.0.ms_out.bias").data;
    w.cl_gamma_ms = get("net.cross_layers.0.gamma_ms").data;
    w.cl_ref = load_cnx("net.cross_layers.0.refine", 48, 7);
    w.up2_w = pack_conv_w(get("net.up2_proj.weight")); w.up2_b = get("net.up2_proj.bias").data;
    w.dec2_dw_w = pack_dw_w(get("net.dec2.0.weight")); w.dec2_dw_b = get("net.dec2.0.bias").data;
    w.dec2_pw_w = pack_conv_w(get("net.dec2.1.weight")); w.dec2_pw_b = get("net.dec2.1.bias").data;
    w.up1_w = pack_conv_w(get("net.up1_proj.weight")); w.up1_b = get("net.up1_proj.bias").data;
    w.head0_w = pack_conv_w(get("net.head.0.weight")); w.head0_b = get("net.head.0.bias").data;
    w.head2_w = pack_conv_w(get("net.head.2.weight")); w.head2_b = get("net.head.2.bias").data;
    return w;
}

void cpu_ln(const float* in, const float* w, const float* b, float* out, int npix, int C, bool gelu) {
    const float invC = 1.0f / (float)C;
    for (int p = 0; p < npix; ++p) {
        const float* x = in + (size_t)p * C;
        float* y = out + (size_t)p * C;
        float s = 0.0f;
        for (int c = 0; c < C; ++c) s += x[c];
        float m = s * invC;
        float vs = 0.0f;
        for (int c = 0; c < C; ++c) { float d = x[c] - m; vs += d * d; }
        float inv = 1.0f / std::sqrt(vs * invC + 1e-6f);
        if (gelu) {
            for (int c = 0; c < C; ++c) y[c] = cpu_gelu((x[c] - m) * inv * w[c] + b[c]);
        } else {
            for (int c = 0; c < C; ++c) y[c] = (x[c] - m) * inv * w[c] + b[c];
        }
    }
}

void cpu_pw(const float* in, const float* W, const float* B, float* out, int npix, int Ci, int Co, bool gelu) {
    for (int p = 0; p < npix; ++p) {
        const float* x = in + (size_t)p * Ci;
        float* y = out + (size_t)p * Co;
        if (B) std::memcpy(y, B, (size_t)Co * sizeof(float));
        else std::memset(y, 0, (size_t)Co * sizeof(float));
        for (int ci = 0; ci < Ci; ++ci) {
            const float xv = x[ci];
            const float* wrow = W + (size_t)ci * Co;
            for (int co = 0; co < Co; ++co) y[co] += xv * wrow[co];
        }
        if (gelu) for (int co = 0; co < Co; ++co) y[co] = cpu_gelu(y[co]);
    }
}

void cpu_dw(const float* in, const float* W, const float* B, float* out, int H, int Ww, int C, int K) {
    const int pad = K / 2;
    for (int y = 0; y < H; ++y) {
        for (int x = 0; x < Ww; ++x) {
            float* dst = out + ((size_t)y * Ww + x) * C;
            std::memcpy(dst, B, (size_t)C * sizeof(float));
            for (int ky = 0; ky < K; ++ky) {
                int iy = y + ky - pad;
                if (iy < 0 || iy >= H) continue;
                for (int kx = 0; kx < K; ++kx) {
                    int ix = x + kx - pad;
                    if (ix < 0 || ix >= Ww) continue;
                    const float* src = in + ((size_t)iy * Ww + ix) * C;
                    const float* w = W + (size_t)(ky * K + kx) * C;
                    for (int c = 0; c < C; ++c) dst[c] += src[c] * w[c];
                }
            }
        }
    }
}

void cpu_conv3x3(const float* in, const float* W, const float* B, float* out,
                 int H, int Ww, int Ci, int Co, int stride, bool gelu) {
    const int Ho = (H + stride - 1) / stride, Wo = (Ww + stride - 1) / stride;
    for (int yo = 0; yo < Ho; ++yo) {
        int yi0 = yo * stride - 1;
        for (int xo = 0; xo < Wo; ++xo) {
            int xi0 = xo * stride - 1;
            float* dst = out + ((size_t)yo * Wo + xo) * Co;
            std::memcpy(dst, B, (size_t)Co * sizeof(float));
            for (int ky = 0; ky < 3; ++ky) {
                int yi = yi0 + ky;
                if (yi < 0 || yi >= H) continue;
                for (int kx = 0; kx < 3; ++kx) {
                    int xi = xi0 + kx;
                    if (xi < 0 || xi >= Ww) continue;
                    const float* src = in + ((size_t)yi * Ww + xi) * Ci;
                    const float* wk = W + (size_t)(ky * 3 + kx) * Ci * Co;
                    for (int ci = 0; ci < Ci; ++ci) {
                        float xv = src[ci];
                        const float* wr = wk + (size_t)ci * Co;
                        for (int co = 0; co < Co; ++co) dst[co] += xv * wr[co];
                    }
                }
            }
            if (gelu) for (int co = 0; co < Co; ++co) dst[co] = cpu_gelu(dst[co]);
        }
    }
}

void cpu_convnext(const float* in, int H, int Ww, const CpuConvNeXt& b, float* out,
                  std::vector<float>& t1, std::vector<float>& t2) {
    const int np = H * Ww, C = b.C;
    t1.resize((size_t)np * C);
    t2.resize((size_t)np * C * 2);
    cpu_dw(in, b.dw_w.data(), b.dw_b.data(), t1.data(), H, Ww, C, b.K);
    cpu_ln(t1.data(), b.norm_w.data(), b.norm_b.data(), t1.data(), np, C, false);
    cpu_pw(t1.data(), b.pw1_w.data(), b.pw1_b.data(), t2.data(), np, C, C * 2, true);
    cpu_pw(t2.data(), b.pw2_w.data(), b.pw2_b.data(), out, np, C * 2, C, false);
    for (int p = 0; p < np; ++p) {
        float* y = out + (size_t)p * C;
        const float* x = in + (size_t)p * C;
        for (int c = 0; c < C; ++c) y[c] = x[c] + b.gamma[c] * y[c];
    }
}

void cpu_bilinear(const float* in, int sh, int sw, float* out, int dh, int dw, int C, const float* skip) {
    const float sy_scale = (float)sh / (float)dh, sx_scale = (float)sw / (float)dw;
    for (int y = 0; y < dh; ++y) {
        float sy = std::clamp(((float)y + 0.5f) * sy_scale - 0.5f, 0.0f, (float)(sh - 1));
        int iy0 = (int)sy, iy1 = std::min(iy0 + 1, sh - 1);
        float fy = sy - (float)iy0;
        for (int x = 0; x < dw; ++x) {
            float sx = std::clamp(((float)x + 0.5f) * sx_scale - 0.5f, 0.0f, (float)(sw - 1));
            int ix0 = (int)sx, ix1 = std::min(ix0 + 1, sw - 1);
            float fx = sx - (float)ix0;
            float w00 = (1.0f - fy) * (1.0f - fx), w01 = (1.0f - fy) * fx;
            float w10 = fy * (1.0f - fx), w11 = fy * fx;
            const float* p00 = in + ((size_t)iy0 * sw + ix0) * C;
            const float* p01 = in + ((size_t)iy0 * sw + ix1) * C;
            const float* p10 = in + ((size_t)iy1 * sw + ix0) * C;
            const float* p11 = in + ((size_t)iy1 * sw + ix1) * C;
            float* dst = out + ((size_t)y * dw + x) * C;
            if (skip) {
                const float* sk = skip + ((size_t)y * dw + x) * C;
                for (int c = 0; c < C; ++c)
                    dst[c] = sk[c] + w00 * p00[c] + w01 * p01[c] + w10 * p10[c] + w11 * p11[c];
            } else {
                for (int c = 0; c < C; ++c)
                    dst[c] = w00 * p00[c] + w01 * p01[c] + w10 * p10[c] + w11 * p11[c];
            }
        }
    }
}

void run_v4_cpu(const V4CpuWeights& w, const float* input_nhw, int N, int H, int Ww,
                int num_threads, float* logits_nhw) {
    const int H2 = (H + 1) / 2, W2 = (Ww + 1) / 2;
    const int H4 = (H2 + 1) / 2, W4 = (W2 + 1) / 2;
    const int H8 = (H4 + 1) / 2, W8 = (W4 + 1) / 2;
    const int H16 = (H8 + 1) / 2, W16 = (W8 + 1) / 2;
    const int np1 = H * Ww, np2 = H2 * W2, np4 = H4 * W4, np8 = H8 * W8, np16 = H16 * W16;

    // Cache e1/e2/f4 per frame if <= 1 GiB total RAM, else recompute in pass 2.
    size_t per_frame_bytes = ((size_t)np1 * 16 + (size_t)np2 * 32 + (size_t)np4 * 48) * sizeof(float);
    bool cache_feats = ((size_t)N * per_frame_bytes <= 1024ULL * 1024 * 1024);
    std::vector<std::vector<float>> e1_all, e2_all, f4_all;
    if (cache_feats) {
        e1_all.resize(N); e2_all.resize(N); f4_all.resize(N);
    }

    auto encode_frame = [&](int n, std::vector<float>& e1, std::vector<float>& e2, std::vector<float>& f4) {
        const float* luma = input_nhw + (size_t)n * np1;
        std::vector<float> x2((size_t)np1 * 2);
        for (int y = 0; y < H; ++y) {
            int ya = std::max(0, y - 1), yb = std::min(H - 1, y + 1);
            for (int x = 0; x < Ww; ++x) {
                int xa = std::max(0, x - 1), xb = std::min(Ww - 1, x + 1);
                float s = 0.0f; int cnt = 0;
                for (int yy = ya; yy <= yb; ++yy)
                    for (int xx = xa; xx <= xb; ++xx) { s += luma[yy * Ww + xx]; ++cnt; }
                float v = luma[y * Ww + x];
                x2[(y * Ww + x) * 2 + 0] = v;
                x2[(y * Ww + x) * 2 + 1] = 4.0f * (v - s / (float)cnt);
            }
        }
        e1.resize((size_t)np1 * 16);
        std::vector<float> t1((size_t)np1 * 16), t2;
        cpu_conv3x3(x2.data(), w.e1_c0_w.data(), w.e1_c0_b.data(), e1.data(), H, Ww, 2, 16, 1, true);
        cpu_dw(e1.data(), w.e1_dw_w.data(), w.e1_dw_b.data(), t1.data(), H, Ww, 16, 3);
        cpu_pw(t1.data(), w.e1_pw_w.data(), w.e1_pw_b.data(), e1.data(), np1, 16, 16, true);

        std::vector<float> e2a((size_t)np2 * 32);
        e2.resize((size_t)np2 * 32);
        cpu_conv3x3(e1.data(), w.e2_c0_w.data(), w.e2_c0_b.data(), e2a.data(), H, Ww, 16, 32, 2, false);
        cpu_ln(e2a.data(), w.e2_ln_w.data(), w.e2_ln_b.data(), e2a.data(), np2, 32, true);
        cpu_convnext(e2a.data(), H2, W2, w.e2_blk, e2.data(), t1, t2);

        std::vector<float> e4a((size_t)np4 * 48), e4b((size_t)np4 * 48);
        cpu_conv3x3(e2.data(), w.e4_c0_w.data(), w.e4_c0_b.data(), e4a.data(), H2, W2, 32, 48, 2, false);
        cpu_ln(e4a.data(), w.e4_ln_w.data(), w.e4_ln_b.data(), e4a.data(), np4, 48, true);
        cpu_convnext(e4a.data(), H4, W4, w.e4_blk, e4b.data(), t1, t2);

        std::vector<float> pms_d((size_t)np8 * 24), pms_b((size_t)np8 * 24), pms_up((size_t)np4 * 24);
        cpu_conv3x3(e4b.data(), w.pms_d0_w.data(), w.pms_d0_b.data(), pms_d.data(), H4, W4, 48, 24, 2, false);
        cpu_ln(pms_d.data(), w.pms_ln_w.data(), w.pms_ln_b.data(), pms_d.data(), np8, 24, true);
        cpu_convnext(pms_d.data(), H8, W8, w.pms_blk, pms_b.data(), t1, t2);
        cpu_bilinear(pms_b.data(), H8, W8, pms_up.data(), H4, W4, 24, nullptr);
        f4.resize((size_t)np4 * 48);
        cpu_pw(pms_up.data(), w.pms_proj_w.data(), w.pms_proj_b.data(), f4.data(), np4, 24, 48, false);
        for (int p = 0; p < np4; ++p)
            for (int c = 0; c < 48; ++c)
                f4[(size_t)p * 48 + c] = e4b[(size_t)p * 48 + c] + w.pms_gamma[c] * f4[(size_t)p * 48 + c];
    };

    // Global accumulators
    std::vector<float> h_max((size_t)np2 * 32, -1e30f), h_sum((size_t)np2 * 32, 0.0f);
    std::vector<float> c_max((size_t)np4 * 48, -1e30f), c_sum((size_t)np4 * 48, 0.0f), c_sumsq((size_t)np4 * 48, 0.0f);
    std::vector<float> c_peak((size_t)np4 * 4, -1e30f), c_mass((size_t)np4 * 4, 0.0f), c_pnum((size_t)np4 * 192, 0.0f);
    std::mutex acc_mu;

    openfocus::parallel_bands(N, 1, num_threads, [&](int64_t n0, int64_t n1) {
        for (int n = (int)n0; n < (int)n1; ++n) {
            std::vector<float> e1_l, e2_l, f4_l;
            auto& e1 = cache_feats ? e1_all[n] : e1_l;
            auto& e2 = cache_feats ? e2_all[n] : e2_l;
            auto& f4 = cache_feats ? f4_all[n] : f4_l;
            encode_frame(n, e1, e2, f4);

            std::vector<float> fn((size_t)np4 * 48), qraw((size_t)np4 * 4), vraw((size_t)np4 * 48);
            cpu_ln(f4.data(), w.cl_in_w.data(), w.cl_in_b.data(), fn.data(), np4, 48, false);
            cpu_pw(fn.data(), w.cl_sq_w.data(), nullptr, qraw.data(), np4, 48, 4, false);
            cpu_pw(fn.data(), w.cl_sv_w.data(), nullptr, vraw.data(), np4, 48, 48, false);

            std::lock_guard<std::mutex> lk(acc_mu);
            for (size_t i = 0; i < e2.size(); ++i) {
                h_max[i] = std::max(h_max[i], e2[i]);
                h_sum[i] += e2[i];
            }
            for (size_t i = 0; i < f4.size(); ++i) {
                float v = f4[i];
                c_max[i] = std::max(c_max[i], v);
                c_sum[i] += v;
                c_sumsq[i] += v * v;
            }
            for (int p = 0; p < np4; ++p) {
                for (int k = 0; k < 4; ++k) {
                    float ql = qraw[(size_t)p * 4 + k] * 0.14433756729740643f;
                    float old_p = c_peak[(size_t)p * 4 + k];
                    float new_p = std::max(old_p, ql);
                    float osc = (old_p < -1e29f) ? 0.0f : std::exp(old_p - new_p);
                    float wt = std::exp(ql - new_p);
                    c_peak[(size_t)p * 4 + k] = new_p;
                    c_mass[(size_t)p * 4 + k] = c_mass[(size_t)p * 4 + k] * osc + wt;
                    float* dst = c_pnum.data() + ((size_t)p * 4 + k) * 48;
                    const float* vv = vraw.data() + (size_t)p * 48;
                    for (int c = 0; c < 48; ++c) dst[c] = dst[c] * osc + vv[c] * wt;
                }
            }
        }
    });

    const float invN = 1.0f / (float)N;
    for (auto& v : h_sum) v *= invN;
    std::vector<float> c_mean((size_t)np4 * 48), c_std((size_t)np4 * 48), protos((size_t)np4 * 192), su_cat((size_t)np4 * 336);
    for (int p = 0; p < np4; ++p) {
        for (int c = 0; c < 48; ++c) {
            size_t i = (size_t)p * 48 + c;
            float mn = c_sum[i] * invN;
            float vr = std::max(0.0f, c_sumsq[i] * invN - mn * mn);
            float sd = std::sqrt(vr + 1e-6f);
            c_mean[i] = mn; c_std[i] = sd;
            su_cat[(size_t)p * 336 + c] = c_max[i];
            su_cat[(size_t)p * 336 + 48 + c] = mn;
            su_cat[(size_t)p * 336 + 96 + c] = sd;
        }
        for (int k = 0; k < 4; ++k) {
            float im = 1.0f / std::max(c_mass[(size_t)p * 4 + k], 1e-12f);
            for (int c = 0; c < 48; ++c) {
                float pv = c_pnum[((size_t)p * 4 + k) * 48 + c] * im;
                protos[((size_t)p * 4 + k) * 48 + c] = pv;
                su_cat[(size_t)p * 336 + 144 + k * 48 + c] = pv;
            }
        }
    }

    // GlobalSummaryUNet
    std::vector<float> s4a((size_t)np4 * 48), s4((size_t)np4 * 48);
    std::vector<float> s8a((size_t)np8 * 48), s8((size_t)np8 * 48), s8u((size_t)np8 * 48), u8((size_t)np8 * 48);
    std::vector<float> s16a((size_t)np16 * 48), s16((size_t)np16 * 48);
    std::vector<float> s4u((size_t)np4 * 48), u4((size_t)np4 * 48), t1, t2;
    cpu_pw(su_cat.data(), w.su_in_w.data(), w.su_in_b.data(), s4a.data(), np4, 336, 48, false);
    cpu_convnext(s4a.data(), H4, W4, w.su_iblk, s4.data(), t1, t2);
    cpu_conv3x3(s4.data(), w.su_d8_w.data(), w.su_d8_b.data(), s8a.data(), H4, W4, 48, 48, 2, false);
    cpu_ln(s8a.data(), w.su_d8_ln_w.data(), w.su_d8_ln_b.data(), s8a.data(), np8, 48, true);
    cpu_convnext(s8a.data(), H8, W8, w.su_d8_blk, s8.data(), t1, t2);
    cpu_conv3x3(s8.data(), w.su_d16_w.data(), w.su_d16_b.data(), s16a.data(), H8, W8, 48, 48, 2, false);
    cpu_ln(s16a.data(), w.su_d16_ln_w.data(), w.su_d16_ln_b.data(), s16a.data(), np16, 48, true);
    cpu_convnext(s16a.data(), H16, W16, w.su_d16_blk, s16.data(), t1, t2);
    cpu_bilinear(s16.data(), H16, W16, s8u.data(), H8, W8, 48, s8.data());
    cpu_conv3x3(s8u.data(), w.su_u8_w.data(), w.su_u8_b.data(), u8.data(), H8, W8, 48, 48, 1, true);
    cpu_bilinear(u8.data(), H8, W8, s4u.data(), H4, W4, 48, s4.data());
    cpu_conv3x3(s4u.data(), w.su_u4_w.data(), w.su_u4_b.data(), u4.data(), H4, W4, 48, 48, 1, true);

    std::vector<float> ref_feat((size_t)np4 * 48), pdelta((size_t)np4 * 192), pk((size_t)np4 * 192), pv((size_t)np4 * 192);
    cpu_pw(u4.data(), w.su_ref_w.data(), w.su_ref_b.data(), ref_feat.data(), np4, 48, 48, false);
    cpu_pw(u4.data(), w.su_pdelta_w.data(), w.su_pdelta_b.data(), pdelta.data(), np4, 48, 192, false);
    for (size_t i = 0; i < pdelta.size(); ++i) pdelta[i] += protos[i];
    cpu_pw(pdelta.data(), w.su_pk_w.data(), nullptr, pk.data(), np4 * 4, 48, 48, false);
    cpu_pw(pdelta.data(), w.su_pv_w.data(), nullptr, pv.data(), np4 * 4, 48, 48, false);

    // PASS 2
    openfocus::parallel_bands(N, 1, num_threads, [&](int64_t n0, int64_t n1) {
        std::vector<float> fn((size_t)np4 * 48), lq((size_t)np4 * 48), cat4((size_t)np4 * 288);
        std::vector<float> f4t((size_t)np4 * 48), f4u((size_t)np4 * 48), f4m((size_t)np4 * 48), f4r((size_t)np4 * 48);
        std::vector<float> m8a((size_t)np8 * 24), m8((size_t)np8 * 24), m16a((size_t)np16 * 24), m16((size_t)np16 * 24);
        std::vector<float> m8u((size_t)np8 * 24), mu8((size_t)np8 * 24), m4u((size_t)np4 * 24);
        std::vector<float> hccat((size_t)np2 * 96), e2t((size_t)np2 * 32), e2u((size_t)np2 * 32), e2r((size_t)np2 * 32);
        std::vector<float> up2p((size_t)np4 * 32), u2((size_t)np2 * 32), d2((size_t)np2 * 32);
        std::vector<float> up1p((size_t)np2 * 16), u1((size_t)np1 * 16), h0((size_t)np1 * 16), lt1, lt2;
        for (int n = (int)n0; n < (int)n1; ++n) {
            std::vector<float> e1_l, e2_l, f4_l;
            const auto& e1 = cache_feats ? e1_all[n] : e1_l;
            const auto& e2 = cache_feats ? e2_all[n] : e2_l;
            const auto& f4 = cache_feats ? f4_all[n] : f4_l;
            if (!cache_feats) encode_frame(n, e1_l, e2_l, f4_l);

            cpu_ln(f4.data(), w.cl_out_w.data(), w.cl_out_b.data(), fn.data(), np4, 48, false);
            cpu_pw(fn.data(), w.cl_lq_w.data(), nullptr, lq.data(), np4, 48, 48, false);
            for (int p = 0; p < np4; ++p) {
                float* dst = cat4.data() + (size_t)p * 288;
                const float* fv = f4.data() + (size_t)p * 48;
                for (int c = 0; c < 48; ++c) {
                    size_t i = (size_t)p * 48 + c;
                    dst[c] = fv[c];
                    dst[48 + c] = fv[c] - c_max[i];
                    dst[96 + c] = fv[c] - c_mean[i];
                    dst[144 + c] = fv[c] - ref_feat[i];
                    dst[192 + c] = c_std[i];
                }
                for (int hd = 0; hd < 3; ++hd) {
                    const float* qh = lq.data() + (size_t)p * 48 + hd * 16;
                    float sc[4], mx = -1e30f;
                    for (int k = 0; k < 4; ++k) {
                        const float* kh = pk.data() + ((size_t)p * 4 + k) * 48 + hd * 16;
                        float d = 0.0f;
                        for (int i = 0; i < 16; ++i) d += qh[i] * kh[i];
                        sc[k] = d * 0.25f;
                        mx = std::max(mx, sc[k]);
                    }
                    float sm = 0.0f;
                    for (int k = 0; k < 4; ++k) { sc[k] = std::exp(sc[k] - mx); sm += sc[k]; }
                    float is = 1.0f / sm;
                    for (int k = 0; k < 4; ++k) sc[k] *= is;
                    float* out_h = dst + 240 + hd * 16;
                    std::memset(out_h, 0, 16 * sizeof(float));
                    for (int k = 0; k < 4; ++k) {
                        const float* vh = pv.data() + ((size_t)p * 4 + k) * 48 + hd * 16;
                        for (int i = 0; i < 16; ++i) out_h[i] += sc[k] * vh[i];
                    }
                }
            }
            cpu_pw(cat4.data(), w.cl_fp_w.data(), w.cl_fp_b.data(), f4t.data(), np4, 288, 48, false);
            cpu_ln(f4t.data(), w.cl_fp_ln_w.data(), w.cl_fp_ln_b.data(), f4t.data(), np4, 48, true);
            for (int p = 0; p < np4; ++p)
                for (int c = 0; c < 48; ++c)
                    f4u[(size_t)p * 48 + c] = f4[(size_t)p * 48 + c] + w.cl_gamma[c] * f4t[(size_t)p * 48 + c];

            cpu_conv3x3(f4u.data(), w.ms_d8_w.data(), w.ms_d8_b.data(), m8a.data(), H4, W4, 48, 24, 2, false);
            cpu_ln(m8a.data(), w.ms_d8_ln_w.data(), w.ms_d8_ln_b.data(), m8a.data(), np8, 24, true);
            cpu_convnext(m8a.data(), H8, W8, w.ms_d8_blk, m8.data(), lt1, lt2);
            cpu_conv3x3(m8.data(), w.ms_d16_w.data(), w.ms_d16_b.data(), m16a.data(), H8, W8, 24, 24, 2, false);
            cpu_ln(m16a.data(), w.ms_d16_ln_w.data(), w.ms_d16_ln_b.data(), m16a.data(), np16, 24, true);
            cpu_convnext(m16a.data(), H16, W16, w.ms_d16_blk, m16.data(), lt1, lt2);
            cpu_bilinear(m16.data(), H16, W16, m8u.data(), H8, W8, 24, m8.data());
            cpu_conv3x3(m8u.data(), w.ms_u8_w.data(), w.ms_u8_b.data(), mu8.data(), H8, W8, 24, 24, 1, true);
            cpu_bilinear(mu8.data(), H8, W8, m4u.data(), H4, W4, 24, nullptr);
            cpu_pw(m4u.data(), w.ms_out_w.data(), w.ms_out_b.data(), f4m.data(), np4, 24, 48, false);
            for (int p = 0; p < np4; ++p)
                for (int c = 0; c < 48; ++c)
                    f4m[(size_t)p * 48 + c] = f4u[(size_t)p * 48 + c] + w.cl_gamma_ms[c] * f4m[(size_t)p * 48 + c];
            cpu_convnext(f4m.data(), H4, W4, w.cl_ref, f4r.data(), lt1, lt2);

            for (int p = 0; p < np2; ++p) {
                float* dst = hccat.data() + (size_t)p * 96;
                for (int c = 0; c < 32; ++c) {
                    size_t i = (size_t)p * 32 + c;
                    dst[c] = e2[i]; dst[32 + c] = e2[i] - h_max[i]; dst[64 + c] = e2[i] - h_sum[i];
                }
            }
            cpu_pw(hccat.data(), w.hc_fp_w.data(), w.hc_fp_b.data(), e2t.data(), np2, 96, 32, false);
            cpu_ln(e2t.data(), w.hc_ln_w.data(), w.hc_ln_b.data(), e2t.data(), np2, 32, true);
            for (int p = 0; p < np2; ++p)
                for (int c = 0; c < 32; ++c)
                    e2u[(size_t)p * 32 + c] = e2[(size_t)p * 32 + c] + w.hc_gamma[c] * e2t[(size_t)p * 32 + c];
            cpu_convnext(e2u.data(), H2, W2, w.hc_ref, e2r.data(), lt1, lt2);

            cpu_pw(f4r.data(), w.up2_w.data(), w.up2_b.data(), up2p.data(), np4, 48, 32, false);
            cpu_bilinear(up2p.data(), H4, W4, u2.data(), H2, W2, 32, e2r.data());
            cpu_dw(u2.data(), w.dec2_dw_w.data(), w.dec2_dw_b.data(), e2t.data(), H2, W2, 32, 3);
            cpu_pw(e2t.data(), w.dec2_pw_w.data(), w.dec2_pw_b.data(), d2.data(), np2, 32, 32, true);
            for (size_t i = 0; i < d2.size(); ++i) d2[i] += u2[i];
            cpu_pw(d2.data(), w.up1_w.data(), w.up1_b.data(), up1p.data(), np2, 32, 16, false);
            cpu_bilinear(up1p.data(), H2, W2, u1.data(), H, Ww, 16, e1.data());
            cpu_conv3x3(u1.data(), w.head0_w.data(), w.head0_b.data(), h0.data(), H, Ww, 16, 16, 1, true);
            cpu_pw(h0.data(), w.head2_w.data(), w.head2_b.data(), logits_nhw + (size_t)n * np1, np1, 16, 1, false);
        }
    });
}

std::mutex& v4_gpu_mutex() { static std::mutex mu; return mu; }
std::unique_ptr<V4OpenClEngine>& v4_gpu_instance() {
    (void)openfocus::gpu::OpenClLibrary::shared();
    static std::unique_ptr<V4OpenClEngine> eng;
    return eng;
}

std::mutex g_v4_cpu_mu;
std::unique_ptr<V4CpuWeights> g_v4_cpu;

std::mutex g_arch_mu;
std::unordered_map<std::string, std::pair<FileKey, StackMffArch>> g_arch_cache;

}  // namespace

StackMffNativeInfo stackmff_native_info() {
    static std::once_flag flag;
    static StackMffNativeInfo info;
    std::call_once(flag, []() {
        info.has_avx2 = openfocus::simd::use_avx2();
        try {
            std::string err;
            auto ctx = OpenClContext::create_default(&err, false);
            if (ctx && ctx->is_valid()) {
                info.gpu_available = true;
                info.gpu_name = ctx->device_info().device_name;
                info.gpu_vram_bytes = ctx->device_info().global_mem_bytes;
                info.gpu_compute_units = ctx->device_info().compute_units;
            }
        } catch (...) {
            info.gpu_available = false;
        }
    });
    return info;
}

StackMffArch stackmff_detect_arch(const std::string& onnx_path) {
    FileKey key = make_file_key(onnx_path);
    if (key.size == 0) return StackMffArch::Unknown;
    {
        std::lock_guard<std::mutex> lk(g_arch_mu);
        auto it = g_arch_cache.find(onnx_path);
        if (it != g_arch_cache.end() && it->second.first == key) {
            return it->second.second;
        }
    }
    StackMffArch arch = StackMffArch::Unknown;
    try {
        auto seq = openfocus::onnx_mini::load_onnx_f32_initializers_seq(onnx_path);
        bool has_v4_enc = false, has_v4_cl = false, has_v4_head = false;
        for (const auto& t : seq) {
            if (t.name == "net.enc1.0.weight") has_v4_enc = true;
            else if (t.name == "net.cross_layers.0.summary_q.weight") has_v4_cl = true;
            else if (t.name == "net.head.2.weight") has_v4_head = true;
        }
        if (has_v4_enc && has_v4_cl && has_v4_head) {
            arch = StackMffArch::V4Flash;
        } else if (seq.size() == 108
                   && seq[0].dims.size() == 4 && seq[0].dims[0] == 48 && seq[0].dims[1] == 1
                   && seq[0].dims[2] == 4 && seq[0].dims[3] == 4
                   && seq[107].dims.size() == 2 && seq[107].dims[0] == 48 && seq[107].dims[1] == 16) {
            arch = StackMffArch::V123Loop;
        }
    } catch (...) {
        arch = StackMffArch::Unknown;
    }
    {
        std::lock_guard<std::mutex> lk(g_arch_mu);
        g_arch_cache[onnx_path] = {key, arch};
    }
    return arch;
}

bool stackmff_v4_logits(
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
            std::lock_guard<std::mutex> lk(v4_gpu_mutex());
            auto& eng = v4_gpu_instance();
            if (!eng) eng = std::make_unique<V4OpenClEngine>();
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
        std::lock_guard<std::mutex> lk(g_v4_cpu_mu);
        if (!g_v4_cpu || !(g_v4_cpu->key == key)) {
            g_v4_cpu = std::make_unique<V4CpuWeights>(load_v4_cpu_weights(onnx_path));
        }
        run_v4_cpu(*g_v4_cpu, input_nhw, N, H, W, num_threads, out_logits_nhw);
        if (actual_backend) *actual_backend = "CPU";
        return true;
    } catch (const std::exception& e) {
        if (error_out) *error_out = e.what();
        return false;
    }
}

void stackmff_v4_release_gpu_cache() {
    std::lock_guard<std::mutex> lk(v4_gpu_mutex());
    auto& eng = v4_gpu_instance();
    if (eng) eng->release_workspace();
}

void stackmff_release_gpu_cache() {
    stackmff_v4_release_gpu_cache();
    stackmff_v3_release_gpu_cache();
}

}  // namespace openfocus::stackmff
