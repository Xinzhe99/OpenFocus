"""OpenCL ingest, exposure-mean and post-epilogue kernels (V3 Slice B3+B4).

Three device-resident stages share one float working buffer:

* ``k_opencl_ingest`` - uploads an unwarped frame once and, in a single kernel,
  samples it into the common-crop coordinate space (bilinear or bicubic),
  multiplies the per-channel exposure gain and writes the fusion working
  buffer.  No host round trip, no 128-row CPU exposure loop.
* ``k_opencl_exposure_mean`` - workgroup reduction computing one mean per
  ingested frame on the device; the host only folds a few hundred partial sums.
* ``k_opencl_post_epilogue`` - 1/8 downsample + sigma/8 blur + delta upsample
  (``base_correct``), 7x7/9x9 separable Gaussian unsharp mask in local memory
  (``sharpen_output``) and output quantization, with exactly one device->host
  readback of the final output.

Every entry point raises :class:`GpuError` when OpenCL is unavailable or a
kernel fails, so callers can fall back to their CPU path.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from fusion_methods._openfocus_gpu_base import (
    GpuBase,
    GpuError,
    ModuleProgramCache,
    _check_cancel,
    _enqueue_kernel,
)

_TILE = 16
_HALO = 4
_EDGE = _TILE + 2 * _HALO
_MAX_CHANNELS = 4
_LOCAL_MEM = _MAX_CHANNELS * (_EDGE * _EDGE + _EDGE * _TILE) * 4

_KERNELS = r'''
#define TILE 16
#define HALO 4
#define EDGE (TILE + 2 * HALO)
#define MAXC 4

static int reflect101(int p, int n) {
    if (n <= 1) return 0;
    int period = 2 * n - 2;
    p %= period;
    if (p < 0) p += period;
    return p >= n ? period - p : p;
}

static float channel_gain(const float4 gain, int c) {
    return c == 0 ? gain.x : (c == 1 ? gain.y : (c == 2 ? gain.z : gain.w));
}

// OpenCV-compatible bilinear (float weights) with zero border.
#define SAMPLE_BILINEAR(NAME, T, CONV) \
static float NAME(__global const T* src, int H, int W, int C, int c, float sx, float sy) { \
    int ix = (int)floor(sx), iy = (int)floor(sy); \
    float fx = sx - (float)ix, fy = sy - (float)iy; \
    float v00 = 0.0f, v01 = 0.0f, v10 = 0.0f, v11 = 0.0f; \
    if (ix >= 0 && iy >= 0 && ix < W && iy < H) \
        v00 = CONV(src[((size_t)iy * W + ix) * C + c]); \
    if (ix + 1 >= 0 && iy >= 0 && ix + 1 < W && iy < H) \
        v01 = CONV(src[((size_t)iy * W + ix + 1) * C + c]); \
    if (ix >= 0 && iy + 1 >= 0 && ix < W && iy + 1 < H) \
        v10 = CONV(src[((size_t)(iy + 1) * W + ix) * C + c]); \
    if (ix + 1 >= 0 && iy + 1 >= 0 && ix + 1 < W && iy + 1 < H) \
        v11 = CONV(src[((size_t)(iy + 1) * W + ix + 1) * C + c]); \
    float top = v00 + (v01 - v00) * fx; \
    float bottom = v10 + (v11 - v10) * fx; \
    return top + (bottom - top) * fy; \
}

#define CUBIC_A (-0.75f)
static float cubic_weight(float x) {
    x = fabs(x);
    if (x <= 1.0f) return ((CUBIC_A + 2.0f) * x - (CUBIC_A + 3.0f)) * x * x + 1.0f;
    if (x < 2.0f) return (((x - 5.0f) * x + 8.0f) * x - 4.0f) * CUBIC_A;
    return 0.0f;
}

// OpenCV-compatible bicubic (Catmull-Rom, A = -0.75) with zero border.
#define SAMPLE_BICUBIC(NAME, T, CONV) \
static float NAME(__global const T* src, int H, int W, int C, int c, float sx, float sy) { \
    int ix = (int)floor(sx), iy = (int)floor(sy); \
    float fx = sx - (float)ix, fy = sy - (float)iy; \
    float acc = 0.0f; \
    for (int j = -1; j <= 2; ++j) { \
        int yy = iy + j; \
        float wy = cubic_weight((float)j - fy); \
        if (yy < 0 || yy >= H) continue; \
        float row = 0.0f; \
        for (int i = -1; i <= 2; ++i) { \
            int xx = ix + i; \
            if (xx < 0 || xx >= W) continue; \
            row += cubic_weight((float)i - fx) * CONV(src[((size_t)yy * W + xx) * C + c]); \
        } \
        acc += wy * row; \
    } \
    return acc; \
}

SAMPLE_BILINEAR(sample_bilin_u8, uchar, CL_CONV_U8)
SAMPLE_BILINEAR(sample_bilin_u16, ushort, CL_CONV_U16)
SAMPLE_BILINEAR(sample_bilin_f32, float, CL_CONV_F32)
SAMPLE_BICUBIC(sample_bicubic_u8, uchar, CL_CONV_U8)
SAMPLE_BICUBIC(sample_bicubic_u16, ushort, CL_CONV_U16)
SAMPLE_BICUBIC(sample_bicubic_f32, float, CL_CONV_F32)

#define DEFINE_INGEST(NAME, T, BILIN, BICUB) \
__kernel void NAME(__global const T* src, __global float* dst, __constant float* M, \
                   const float4 gain, const int H, const int W, const int C, \
                   const int OW, const int OH, const int interp, const float hi) { \
    int x = get_global_id(0), y = get_global_id(1); \
    if (x >= OW || y >= OH) return; \
    float w = M[6] * x + M[7] * y + M[8]; \
    float inv = fabs(w) < 1e-10f ? 1e10f : 1.0f / w; \
    float sx = (M[0] * x + M[1] * y + M[2]) * inv; \
    float sy = (M[3] * x + M[4] * y + M[5]) * inv; \
    for (int c = 0; c < C; ++c) { \
        float v = interp == 0 ? BILIN(src, H, W, C, c, sx, sy) \
                             : BICUB(src, H, W, C, c, sx, sy); \
        dst[((size_t)y * OW + x) * C + c] = clamp(v * channel_gain(gain, c), 0.0f, hi); \
    } \
}

DEFINE_INGEST(k_opencl_ingest_u8, uchar, sample_bilin_u8, sample_bicubic_u8)
DEFINE_INGEST(k_opencl_ingest_u16, ushort, sample_bilin_u16, sample_bicubic_u16)
DEFINE_INGEST(k_opencl_ingest_f32, float, sample_bilin_f32, sample_bicubic_f32)

__kernel void k_opencl_exposure_mean(__global const float* src, __global float* partials,
                                     __local float* scratch, const int N) {
    int lid = get_local_id(0), lsz = get_local_size(0);
    float acc = 0.0f;
    for (int i = get_global_id(0); i < N; i += get_global_size(0)) acc += src[i];
    scratch[lid] = acc;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int s = lsz >> 1; s > 0; s >>= 1) {
        if (lid < s) scratch[lid] += scratch[lid + s];
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (lid == 0) partials[get_group_id(0)] = scratch[0];
}

// Exact INTER_AREA box average (fractional weights at the far edges).
__kernel void k_down_area(__global const float* src, __global float* dst,
                          const int H, const int W, const int C, const int DH, const int DW,
                          const float mul) {
    int x = get_global_id(0), y = get_global_id(1), c = get_global_id(2);
    if (x >= DW || y >= DH) return;
    float sy0 = (float)y * H / DH, sy1 = (float)(y + 1) * H / DH;
    float sx0 = (float)x * W / DW, sx1 = (float)(x + 1) * W / DW;
    float acc = 0.0f, wsum = 0.0f;
    for (int yy = (int)sy0; yy < (int)ceil(sy1); ++yy) {
        float wy = fmin(sy1, yy + 1.0f) - fmax(sy0, (float)yy);
        if (wy <= 0.0f) continue;
        for (int xx = (int)sx0; xx < (int)ceil(sx1); ++xx) {
            float wx = fmin(sx1, xx + 1.0f) - fmax(sx0, (float)xx);
            if (wx <= 0.0f) continue;
            acc += wx * wy * src[((size_t)yy * W + xx) * C + c];
            wsum += wx * wy;
        }
    }
    dst[((size_t)y * DW + x) * C + c] = acc / wsum * mul;
}

__kernel void k_blur_h(__global const float* src, __global float* dst, __constant float* kern,
                       const int R, const int H, const int W, const int C) {
    int x = get_global_id(0), y = get_global_id(1), c = get_global_id(2);
    if (x >= W || y >= H) return;
    float acc = 0.0f;
    for (int d = -R; d <= R; ++d)
        acc += kern[d + R] * src[((size_t)y * W + reflect101(x + d, W)) * C + c];
    dst[((size_t)y * W + x) * C + c] = acc;
}

__kernel void k_blur_v(__global const float* src, __global float* dst, __constant float* kern,
                       const int R, const int H, const int W, const int C) {
    int x = get_global_id(0), y = get_global_id(1), c = get_global_id(2);
    if (x >= W || y >= H) return;
    float acc = 0.0f;
    for (int d = -R; d <= R; ++d)
        acc += kern[d + R] * src[((size_t)reflect101(y + d, H) * W + x) * C + c];
    dst[((size_t)y * W + x) * C + c] = acc;
}

__kernel void k_delta(__global float* base, __global float* fused, const int N) {
    int i = get_global_id(0);
    if (i < N) fused[i] = base[i] - fused[i];
}

// cv2.resize(.., INTER_LINEAR) coordinate mapping with edge clamping.
static float sample_delta(__global const float* delta, int SW, int SH, int C, int c,
                          float gx, float gy, float scale_x, float scale_y) {
    float sx = (gx + 0.5f) * scale_x - 0.5f;
    float sy = (gy + 0.5f) * scale_y - 0.5f;
    int ix = (int)floor(sx), iy = (int)floor(sy);
    float fx = sx - (float)ix, fy = sy - (float)iy;
    if (ix < 0) { ix = 0; fx = 0.0f; }
    if (iy < 0) { iy = 0; fy = 0.0f; }
    if (ix >= SW - 1) { ix = SW - 1; fx = 0.0f; }
    if (iy >= SH - 1) { iy = SH - 1; fy = 0.0f; }
    int ix1 = min(ix + 1, SW - 1), iy1 = min(iy + 1, SH - 1);
    float v00 = delta[((size_t)iy * SW + ix) * C + c];
    float v01 = delta[((size_t)iy * SW + ix1) * C + c];
    float v10 = delta[((size_t)iy1 * SW + ix) * C + c];
    float v11 = delta[((size_t)iy1 * SW + ix1) * C + c];
    float top = v00 + (v01 - v00) * fx;
    float bottom = v10 + (v11 - v10) * fx;
    return top + (bottom - top) * fy;
}

__kernel void k_opencl_post_epilogue(__global const float* fused, __global const float* delta,
                                     __global float* out, __constant float* kern,
                                     const int H, const int W, const int C,
                                     const int SH, const int SW,
                                     const float scale_x, const float scale_y,
                                     const int has_delta, const float amount) {
    __local float tile[MAXC][EDGE][EDGE];
    __local float htmp[MAXC][EDGE][TILE];
    int lx = get_local_id(0), ly = get_local_id(1);
    int gx0 = get_group_id(0) * TILE, gy0 = get_group_id(1) * TILE;
    int tid = ly * TILE + lx;
    for (int i = tid; i < C * EDGE * EDGE; i += TILE * TILE) {
        int c = i / (EDGE * EDGE);
        int rem = i - c * (EDGE * EDGE);
        int dy = rem / EDGE, dx = rem - dy * EDGE;
        int gx = gx0 + dx - HALO, gy = gy0 + dy - HALO;
        int rx = reflect101(gx, W), ry = reflect101(gy, H);
        float v = fused[((size_t)ry * W + rx) * C + c];
        if (has_delta) {
            v += sample_delta(delta, SW, SH, C, c, (float)gx, (float)gy, scale_x, scale_y);
            v = clamp(v, 0.0f, 255.0f);
        }
        tile[c][dy][dx] = v;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (amount != 0.0f) {
        for (int i = tid; i < C * EDGE * TILE; i += TILE * TILE) {
            int c = i / (EDGE * TILE);
            int rem = i - c * (EDGE * TILE);
            int dy = rem / TILE, x = rem - dy * TILE;
            float acc = 0.0f;
            for (int d = -HALO; d <= HALO; ++d)
                acc += kern[d + HALO] * tile[c][dy][x + HALO + d];
            htmp[c][dy][x] = acc;
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    int x = gx0 + lx, y = gy0 + ly;
    if (x >= W || y >= H) return;
    for (int c = 0; c < C; ++c) {
        float v = tile[c][ly + HALO][lx + HALO];
        if (amount != 0.0f) {
            float blur = 0.0f;
            for (int d = -HALO; d <= HALO; ++d)
                blur += kern[d + HALO] * htmp[c][ly + HALO + d][lx];
            v = v + amount * (v - blur);
        }
        size_t o = ((size_t)y * W + x) * C + c;
        out[o] = v;
    }
}

__kernel void k_quantize_u8(__global const float* src, __global uchar* dst, const int N) {
    int i = get_global_id(0);
    if (i < N) dst[i] = (uchar)clamp(rint(clamp(src[i], 0.0f, 255.0f)), 0.0f, 255.0f);
}

__kernel void k_quantize_u16(__global const float* src, __global ushort* dst, const int N) {
    int i = get_global_id(0);
    if (i < N) dst[i] = (ushort)clamp(rint(clamp(src[i], 0.0f, 255.0f) * (65535.0f / 255.0f)), 0.0f, 65535.0f);
}

// Device-only bridge from the normalized ingest buffer back to the fused
// source code representation the A/B/C kernels already consume.
#define DEFINE_PACK(NAME, T, MAXV) \
__kernel void NAME(__global const float* src, __global T* dst, \
                   const int n, const int C, const int reverse) { \
    int k = get_global_id(0); \
    if (k >= n) return; \
    for (int c = 0; c < C; ++c) { \
        int sc = (reverse && C == 3) ? (2 - c) : c; \
        float v = rint(src[(size_t)k * C + sc] * (MAXV)); \
        dst[(size_t)k * C + c] = (T)clamp(v, 0.0f, (MAXV)); \
    } \
}

DEFINE_PACK(k_pack_u8, uchar, 255.0f)
DEFINE_PACK(k_pack_u16, ushort, 65535.0f)
'''

_KERNEL_NAMES = (
    'k_opencl_ingest_u8', 'k_opencl_ingest_u16', 'k_opencl_ingest_f32',
    'k_opencl_exposure_mean', 'k_down_area', 'k_blur_h', 'k_blur_v', 'k_delta',
    'k_opencl_post_epilogue', 'k_quantize_u8', 'k_quantize_u16',
    'k_pack_u8', 'k_pack_u16',
)


def _program_source(options=None):
    from fusion_methods._openfocus_gpu_base import _CL_PIXEL_LOAD_PRELUDE
    convert = r'''
#define CL_CONV_U8(x) ((float)(x))
#define CL_CONV_U16(x) ((float)(x))
#define CL_CONV_F32(x) ((float)(x))
'''
    return _CL_PIXEL_LOAD_PRELUDE + convert + _KERNELS


_CACHE = ModuleProgramCache(globals(), _KERNEL_NAMES, _program_source)


def _identity_matrix() -> np.ndarray:
    return np.eye(3, dtype=np.float32).reshape(-1)


def _gain_vector(gain) -> np.ndarray:
    if gain is None:
        return np.ones(4, np.float32)
    values = [float(v) for v in gain] if isinstance(gain, (tuple, list, np.ndarray)) else [float(gain)]
    if not values:
        values = [1.0]
    while len(values) < 4:
        values.append(values[-1])
    return np.asarray(values[:4], np.float32)


def _gaussian_radius(sigma: float, eight_bit: bool = False) -> int:
    # GaussianBlur(ksize=(0,0)): ksize = cvRound(sigma*(3|4)*2+1)|1.
    taps = int(round((6.0 if eight_bit else 8.0) * float(sigma) + 1.0)) | 1
    return (taps - 1) // 2


def _gaussian_kernel(radius: int, sigma: float) -> np.ndarray:
    import cv2
    return cv2.getGaussianKernel(2 * radius + 1, sigma).astype(np.float32).reshape(-1)


def _dtype_tag(dtype) -> str:
    dtype = np.dtype(dtype)
    if dtype == np.uint8:
        return 'u8'
    if dtype == np.uint16:
        return 'u16'
    if dtype.kind == 'f':
        return 'f32'
    raise GpuError(f'Unsupported frame dtype {dtype}')


@dataclass
class DeviceIngestPlan:
    """Per-frame warp/exposure work handed to the resident GPU fusion kernels."""

    matrices: list = field(default_factory=list)       # 3x3 inverse homographies (crop -> source)
    crop_rect: tuple | None = None                     # (x, y, w, h) or None for the full frame
    exposure_gains: list = field(default_factory=list)
    interpolation: str = 'bicubic'
    chain: GpuPostChain | None = None

    def matrix(self, index: int):
        if not self.matrices:
            return None
        return self.matrices[min(index, len(self.matrices) - 1)]

    def gain(self, index: int):
        if not self.exposure_gains:
            return None
        return self.exposure_gains[min(index, len(self.exposure_gains) - 1)]

    def dst_shape(self, height: int, width: int) -> tuple:
        if self.crop_rect is None:
            return int(height), int(width)
        return int(self.crop_rect[3]), int(self.crop_rect[2])


@dataclass
class DeviceEpiloguePlan:
    """Base correction, sharpening and quantization kept on the device."""

    base_frame_index: int | None = None
    base_sigma: float = 32.0
    base_scale: int = 8
    sharpen_strength: int = 0
    out_dtype: np.dtype = np.dtype(np.uint8)
    chain: GpuPostChain | None = None
    applied: bool = False

    def out_mode(self) -> int:
        dtype = np.dtype(self.out_dtype)
        if dtype.kind == 'f':
            return 0
        return 1 if dtype == np.uint8 else 2

    def base_small_shape(self, height: int, width: int, channels: int) -> tuple:
        scale = max(1, int(self.base_scale))
        return max(1, int(height) // scale), max(1, int(width) // scale), int(channels)


class GpuPostChain(GpuBase):
    """Device-resident ingest -> exposure-mean -> epilogue chain with transfer counters."""

    def __init__(self):
        self.frame_uploads = 0
        self.frames_seen = 0
        self.epilogue_uploads = 0
        self.readbacks = 0
        self.epilogue_applied = False
        self._init_device(_CACHE, 'OpenCL GPU post', min_local=_LOCAL_MEM)

    @property
    def gpu_upload_count_per_frame(self) -> float:
        """Raw-frame uploads per ingested frame (1.0 on the zero-roundtrip path)."""
        return self.frame_uploads / self.frames_seen if self.frames_seen else 0.0

    @property
    def gpu_readback_count(self) -> int:
        """Host readbacks issued by this chain (1 for a whole render)."""
        return self.readbacks

    def _ensure_device(self):
        if getattr(self, 'ctx', None) is None:
            self._init_device(_CACHE, 'OpenCL GPU post', min_local=_LOCAL_MEM)

    def _run_on(self, queue, kernel, gsize, *args, lsize=None, wait_for=None):
        """Enqueue on the caller's queue so A/B/C and the chain stay ordered."""
        return _enqueue_kernel(kernel, queue if queue is not None else self.q,
                               gsize if isinstance(gsize, tuple) else (gsize,),
                               (lsize,) if isinstance(lsize, int) else lsize, *args,
                               wait_for=wait_for)

    def ingest_to_device_buffer(self, queue, src_dev_buf, dst_dev_buf, *,
                                src_shape, dst_shape, src_dtype,
                                matrix=None, gain=None, interpolation='bicubic',
                                wait_for=None):
        """Warp + expose + normalize one raw device frame into a working buffer.

        ``src_dev_buf`` holds the raw frame already uploaded to this chain's
        context; ``dst_dev_buf`` is the float32 fusion working buffer.  Nothing
        crosses PCIe and no NumPy array is accepted or returned.
        """
        self._ensure_device()
        src_dtype = np.dtype(src_dtype)
        height, width, channels = (int(v) for v in src_shape)
        dst_height, dst_width = (int(v) for v in dst_shape)
        if channels < 1 or channels > _MAX_CHANNELS:
            raise GpuError(f'Unsupported channel count {channels}')
        matrix_arr = np.ascontiguousarray(np.asarray(
            _identity_matrix() if matrix is None else matrix, np.float32)).reshape(-1)
        if matrix_arr.size != 9:
            raise GpuError('ingest matrix must be a 3x3 homography')
        m_buf = self._buffer(36, self.mf.READ_ONLY | self.mf.COPY_HOST_PTR, hostbuf=matrix_arr)
        try:
            # Normalize the raw integer range into [0, 1] on the way through.
            peak = 1.0 if src_dtype.kind == 'f' else float(np.iinfo(src_dtype).max)
            gain_vec = _gain_vector(gain) / np.float32(peak)
            event = self._run_on(
                queue, self.k[f'k_opencl_ingest_{_dtype_tag(src_dtype)}'], (dst_width, dst_height),
                src_dev_buf, dst_dev_buf, m_buf, gain_vec,
                np.int32(height), np.int32(width), np.int32(channels),
                np.int32(dst_width), np.int32(dst_height),
                np.int32(0 if interpolation == 'linear' else 1), np.float32(1.0),
                wait_for=wait_for)
            self.frames_seen += 1
            return event
        finally:
            self._release_buffer(m_buf)

    def pack_to_codes(self, queue, src_dev_buf, dst_dev_buf, *, pixels, channels,
                      dtype=np.uint8, reverse=False, wait_for=None):
        """Quantize the normalized working buffer back to the A/B/C code layout."""
        self._ensure_device()
        tag = 'u8' if np.dtype(dtype) == np.uint8 else 'u16'
        return self._run_on(queue, self.k[f'k_pack_{tag}'], (int(pixels),),
                            src_dev_buf, dst_dev_buf, np.int32(pixels), np.int32(channels),
                            np.int32(1 if reverse else 0), wait_for=wait_for)

    def downsample_base_on_device(self, queue, frame_dev_buf, base_small_dev_buf,
                                  height, width, channels, scale=8, *, value_scale=1.0,
                                  wait_for=None):
        """Queue the 1/scale area downsample of the base frame, no readback."""
        self._ensure_device()
        small_w, small_h = max(1, int(width) // int(scale)), max(1, int(height) // int(scale))
        return self._run_on(queue, self.k['k_down_area'], (small_w, small_h, int(channels)),
                            frame_dev_buf, base_small_dev_buf,
                            np.int32(height), np.int32(width), np.int32(channels),
                            np.int32(small_h), np.int32(small_w), np.float32(value_scale),
                            wait_for=wait_for)

    def apply_epilogue_on_device(self, queue, fused_dev_buf, base_small_dev_buf,
                                 out_dev_buf, *, height, width, channels,
                                 sigma=32.0, scale=8, sharpen_strength=0,
                                 out_dtype=np.uint8, wait_for=None):
        """Base-correct + sharpen + quantize ``fused_dev_buf`` in place on the device."""
        self._ensure_device()
        height, width, channels = int(height), int(width), int(channels)
        out_mode = (0 if np.dtype(out_dtype).kind == 'f'
                    else (1 if np.dtype(out_dtype) == np.uint8 else 2))
        small_w, small_h = max(1, width // int(scale)), max(1, height // int(scale))
        element_count = height * width * channels
        fused_small = scratch = kern_buf = sharpen_buf = stage_buf = None
        wait = wait_for
        try:
            has_delta = base_small_dev_buf is not None
            if has_delta:
                fused_small = self._buffer(small_w * small_h * channels * 4, self.mf.READ_WRITE)
                scratch = self._buffer(small_w * small_h * channels * 4, self.mf.READ_WRITE)
                sigma_small = float(sigma) / int(scale)
                radius = _gaussian_radius(sigma_small)
                kern = _gaussian_kernel(radius, sigma_small)
                kern_buf = self._buffer(kern.nbytes, self.mf.READ_ONLY | self.mf.COPY_HOST_PTR,
                                        hostbuf=kern)
                gsize_down = (small_w, small_h, channels)
                self._run_on(queue, self.k['k_down_area'], gsize_down, fused_dev_buf, fused_small,
                             np.int32(height), np.int32(width), np.int32(channels),
                             np.int32(small_h), np.int32(small_w), np.float32(1.0),
                             wait_for=wait)
                for src in (fused_small, base_small_dev_buf):
                    self._run_on(queue, self.k['k_blur_h'], gsize_down, src, scratch, kern_buf,
                                 np.int32(radius), np.int32(small_h), np.int32(small_w),
                                 np.int32(channels))
                    self._run_on(queue, self.k['k_blur_v'], gsize_down, scratch, src, kern_buf,
                                 np.int32(radius), np.int32(small_h), np.int32(small_w),
                                 np.int32(channels))
                self._run_on(queue, self.k['k_delta'], (small_w * small_h * channels,),
                             base_small_dev_buf, fused_small,
                             np.int32(small_w * small_h * channels))
            amount = 0.0 if not sharpen_strength else float(sharpen_strength) / 200.0
            sharpen_taps = np.zeros(2 * _HALO + 1, np.float32)
            if amount:
                radius_s = _gaussian_radius(1.0, eight_bit=False)
                sharpen_taps[_HALO - radius_s:_HALO + radius_s + 1] = _gaussian_kernel(radius_s, 1.0)
            sharpen_buf = self._buffer(sharpen_taps.nbytes,
                                       self.mf.READ_ONLY | self.mf.COPY_HOST_PTR,
                                       hostbuf=sharpen_taps)
            # The post kernel reads a halo around every tile, so writing in place
            # would race neighbouring workgroups: quantized output needs a stage.
            if out_mode == 0:
                target = out_dev_buf
            else:
                stage_buf = self._buffer(element_count * 4, self.mf.READ_WRITE)
                target = stage_buf
            event = self._run_on(
                queue, self.k['k_opencl_post_epilogue'],
                (int(math.ceil(width / _TILE)) * _TILE, int(math.ceil(height / _TILE)) * _TILE),
                fused_dev_buf, fused_small if has_delta else target, target, sharpen_buf,
                np.int32(height), np.int32(width), np.int32(channels),
                np.int32(small_h), np.int32(small_w),
                np.float32(small_w / width), np.float32(small_h / height),
                np.int32(1 if has_delta else 0), np.float32(amount),
                lsize=(_TILE, _TILE))
            if out_mode:
                event = self._run_on(queue, self.k['k_quantize_u8' if out_mode == 1 else 'k_quantize_u16'],
                                     (element_count,), stage_buf, out_dev_buf,
                                     np.int32(element_count))
            self.epilogue_applied = True
            return event
        finally:
            for buf in (fused_small, scratch, kern_buf, sharpen_buf,
                        stage_buf if out_mode else None):
                self._release_buffer(buf)

    def note_frame_upload(self):
        """Record one raw-frame upload feeding :meth:`ingest_to_device_buffer`."""
        self.frame_uploads += 1

    def ingest_one(self, frame, matrix=None, gain=None, *, interpolation='linear',
                   clamp_max=255.0, should_cancel=None):
        """Upload one frame once, warp/expose it on the device and read it back.

        ``matrix`` maps destination pixels to source pixels, i.e. the inverse
        of the matrix handed to ``cv2.warpPerspective``.
        """
        self._ensure_device()
        frame = np.ascontiguousarray(frame)
        height, width = frame.shape[:2]
        channels = 1 if frame.ndim == 2 else int(frame.shape[2])
        if channels < 1 or channels > _MAX_CHANNELS:
            raise GpuError(f'Unsupported channel count {channels}')
        output = [None]

        def body(wrap_cb):
            _check_cancel(should_cancel)
            src_buf = self._buffer(max(1, frame.nbytes), self.mf.READ_ONLY | self.mf.COPY_HOST_PTR,
                                   hostbuf=frame)
            dst_buf = self._buffer(height * width * channels * 4, self.mf.READ_WRITE)
            matrix_arr = np.ascontiguousarray(np.asarray(
                _identity_matrix() if matrix is None else matrix, np.float32)).reshape(-1)
            m_buf = self._buffer(36, self.mf.READ_ONLY | self.mf.COPY_HOST_PTR, hostbuf=matrix_arr)
            out = np.empty((height, width, channels) if frame.ndim == 3 else (height, width), np.float32)
            try:
                self.cl.enqueue_copy(self.q, src_buf, frame)
                self._run(self.k[f'k_opencl_ingest_{_dtype_tag(frame.dtype)}'], (width, height),
                          src_buf, dst_buf, m_buf, _gain_vector(gain),
                          np.int32(height), np.int32(width), np.int32(channels),
                          np.int32(width), np.int32(height),
                          np.int32(0 if interpolation == 'linear' else 1), np.float32(clamp_max))
                self.frame_uploads += 1
                self.cl.enqueue_copy(self.q, out, dst_buf)
                self.q.finish()
                self.readbacks += 1
                output[0] = out
            finally:
                self._release_buffer(src_buf)
                self._release_buffer(dst_buf)
                self._release_buffer(m_buf)
            return None

        self._execute_locked(should_cancel, body, 'OpenCL GPU post')
        return output[0]

    def run(self, frames=(), *, matrices=None, gains=None, interpolation='linear',
            fused=None, base=None, sigma=32.0, scale=8, sharpen_strength=None,
            out_dtype=np.float32, clamp_max=255.0, should_cancel=None):
        """Ingest ``frames`` (once each), reduce their means and optionally run the epilogue.

        Returns ``(means, output)`` where ``means`` holds one float32 mean per
        ingested frame and ``output`` is the epilogue result (or ``None``).  The
        fused output is read back exactly once.
        """
        self._ensure_device()
        frames = [np.asarray(frame) for frame in frames]
        if frames:
            height, width = frames[0].shape[:2]
            channels = 1 if frames[0].ndim == 2 else int(frames[0].shape[2])
            if any(frame.shape != frames[0].shape for frame in frames):
                raise GpuError('ingest frames must share one shape')
        else:
            height = width = channels = 0
        if fused is not None:
            fused = np.asarray(fused)
            if frames and fused.shape[:2] != frames[0].shape[:2]:
                raise GpuError('fused output shape does not match the ingested frames')
            height, width = fused.shape[:2]
            channels = 1 if fused.ndim == 2 else int(fused.shape[2])
        if channels < 1 or channels > _MAX_CHANNELS:
            raise GpuError(f'Unsupported channel count {channels}')
        out_mode = 0 if out_dtype is None or np.dtype(out_dtype).kind == 'f' else (
            1 if np.dtype(out_dtype) == np.uint8 else 2)
        mean_out = np.zeros(len(frames), np.float32)
        output = [None]

        def body(wrap_cb):
            if frames:
                mats = matrices if matrices is not None else [_identity_matrix()] * len(frames)
                gs = gains if gains is not None else [None] * len(frames)
                src_bytes = max(1, frames[0].nbytes)
                work_elements = height * width * channels
                work_buf = self._buffer(max(1, work_elements * 4), self.mf.READ_WRITE)
                src_buf = self._buffer(src_bytes, self.mf.READ_ONLY)
                wg = 256
                groups = max(1, min(1024, (work_elements + wg - 1) // wg))
                partials = self._buffer(groups * 4, self.mf.READ_WRITE)
                try:
                    for index, frame in enumerate(frames):
                        _check_cancel(should_cancel)
                        frame = np.ascontiguousarray(frame)
                        self.cl.enqueue_copy(self.q, src_buf, frame)
                        matrix = np.ascontiguousarray(np.asarray(mats[index], np.float32)).reshape(-1)
                        m_buf = self._buffer(36, self.mf.READ_ONLY | self.mf.COPY_HOST_PTR, hostbuf=matrix)
                        gain = _gain_vector(gs[index])
                        self._run(self.k[f'k_opencl_ingest_{_dtype_tag(frame.dtype)}'], (width, height),
                                  src_buf, work_buf, m_buf, gain,
                                  np.int32(frame.shape[0]), np.int32(frame.shape[1]), np.int32(channels),
                                  np.int32(width), np.int32(height),
                                  np.int32(0 if interpolation == 'linear' else 1), np.float32(clamp_max))
                        self.frame_uploads += 1
                        self._run(self.k['k_opencl_exposure_mean'], (wg * groups,), work_buf, partials,
                                  self.cl.LocalMemory(wg * 4), np.int32(work_elements), lsize=wg)
                        sums = np.empty(groups, np.float32)
                        self.cl.enqueue_copy(self.q, sums, partials)
                        self.q.finish()
                        mean_out[index] = math.fsum(float(v) for v in sums) / work_elements
                        self._release_buffer(m_buf)
                finally:
                    self._release_buffer(src_buf)
                    self._release_buffer(work_buf)
                    self._release_buffer(partials)
            if fused is not None:
                output[0] = self._epilogue(fused, base, sigma=sigma, scale=scale,
                                          sharpen_strength=sharpen_strength, out_mode=out_mode,
                                          should_cancel=should_cancel)
            return None

        self._execute_locked(should_cancel, body, 'OpenCL GPU post')
        return mean_out, output[0]

    def _epilogue(self, fused, base, *, sigma, scale, sharpen_strength, out_mode, should_cancel):
        fused = np.ascontiguousarray(fused.astype(np.float32, copy=False))
        height, width = fused.shape[:2]
        channels = 1 if fused.ndim == 2 else int(fused.shape[2])
        shape = (height, width, channels) if fused.ndim == 3 else (height, width)
        small_w, small_h = max(1, width // scale), max(1, height // scale)
        out_dtype = np.float32 if out_mode == 0 else (np.uint8 if out_mode == 1 else np.uint16)
        out_host = np.empty(shape, out_dtype)
        element_count = height * width * channels
        fused_buf = self._buffer(fused.nbytes, self.mf.READ_ONLY)
        stage_buf = self._buffer(element_count * 4, self.mf.READ_WRITE)
        out_buf = stage_buf if out_mode == 0 else self._buffer(max(1, int(out_host.nbytes)), self.mf.WRITE_ONLY)
        self.cl.enqueue_copy(self.q, fused_buf, fused)
        fused_small = base_small = scratch = kern_buf = sharpen_buf = None
        try:
            has_delta = base is not None
            if has_delta:
                fused_small = self._buffer(small_w * small_h * channels * 4, self.mf.READ_WRITE)
                base_small = self._buffer(small_w * small_h * channels * 4, self.mf.READ_WRITE)
                scratch = self._buffer(small_w * small_h * channels * 4, self.mf.READ_WRITE)
                sigma_small = float(sigma) / scale
                radius = _gaussian_radius(sigma_small)
                kern = _gaussian_kernel(radius, sigma_small)
                kern_buf = self._buffer(kern.nbytes, self.mf.READ_ONLY | self.mf.COPY_HOST_PTR, hostbuf=kern)
                gsize_down = (small_w, small_h, channels)
                self._run(self.k['k_down_area'], gsize_down, fused_buf, fused_small,
                          np.int32(height), np.int32(width), np.int32(channels),
                          np.int32(small_h), np.int32(small_w), np.float32(1.0))
                base_arr = np.asarray(base, np.float32)
                if base_arr.shape[:2] != (height, width):
                    raise GpuError('base image shape does not match the fused output')
                if base_arr.ndim == 2 and channels > 1:
                    base_arr = base_arr[..., None]
                if base_arr.ndim == 3 and channels == 1:
                    base_arr = base_arr[..., 0]
                if base_arr.shape[2:] != fused.shape[2:]:
                    raise GpuError('base image channels do not match the fused output')
                base_arr = np.ascontiguousarray(base_arr)
                base_buf = self._buffer(base_arr.nbytes, self.mf.READ_ONLY)
                self.cl.enqueue_copy(self.q, base_buf, base_arr)
                self.epilogue_uploads += 1
                self._run(self.k['k_down_area'], gsize_down, base_buf, base_small,
                          np.int32(height), np.int32(width), np.int32(channels),
                          np.int32(small_h), np.int32(small_w), np.float32(1.0))
                self._release_buffer(base_buf)
                for src in (fused_small, base_small):
                    self._run(self.k['k_blur_h'], gsize_down, src, scratch, kern_buf, np.int32(radius),
                              np.int32(small_h), np.int32(small_w), np.int32(channels))
                    self._run(self.k['k_blur_v'], gsize_down, scratch, src, kern_buf, np.int32(radius),
                              np.int32(small_h), np.int32(small_w), np.int32(channels))
                self._run(self.k['k_delta'], (small_w * small_h * channels,),
                          base_small, fused_small, np.int32(small_w * small_h * channels))
            amount = 0.0 if not sharpen_strength else float(sharpen_strength) / 200.0
            sharpen_taps = np.zeros(2 * _HALO + 1, np.float32)
            if amount:
                radius_s = _gaussian_radius(1.0, eight_bit=False)
                sharpen_taps[_HALO - radius_s:_HALO + radius_s + 1] = _gaussian_kernel(radius_s, 1.0)
            sharpen_buf = self._buffer(sharpen_taps.nbytes, self.mf.READ_ONLY | self.mf.COPY_HOST_PTR,
                                       hostbuf=sharpen_taps)
            self._run(self.k['k_opencl_post_epilogue'],
                      (int(math.ceil(width / _TILE)) * _TILE, int(math.ceil(height / _TILE)) * _TILE),
                      fused_buf, fused_small if has_delta else stage_buf, stage_buf,
                      sharpen_buf,
                      np.int32(height), np.int32(width), np.int32(channels),
                      np.int32(small_h), np.int32(small_w),
                      np.float32(small_w / width), np.float32(small_h / height),
                      np.int32(1 if has_delta else 0), np.float32(amount),
                      lsize=(_TILE, _TILE))
            if out_mode:
                self._run(self.k['k_quantize_u8' if out_mode == 1 else 'k_quantize_u16'],
                          (element_count,), stage_buf, out_buf, np.int32(element_count))
            self.cl.enqueue_copy(self.q, out_host, out_buf)
            self.q.finish()
            self.readbacks += 1
            return out_host
        finally:
            for buf in (fused_buf, stage_buf, out_buf if out_buf is not stage_buf else None,
                        fused_small, base_small, scratch, kern_buf, sharpen_buf):
                self._release_buffer(buf)


def ingest_means(frames, *, matrices=None, gains=None, interpolation='linear',
                 should_cancel=None, chain=None):
    """Warp/expose frames on the device and return their means."""
    chain = chain if chain is not None else GpuPostChain()
    return chain.run(frames, matrices=matrices, gains=gains, interpolation=interpolation,
                     should_cancel=should_cancel)[0]


def base_correction(fused, base=None, *, sigma=32.0, scale=8, sharpen_strength=None,
                    out_dtype=np.float32, should_cancel=None, chain=None):
    """GPU ``base_correct`` (+ optional sharpen/quantize) with one readback."""
    chain = chain if chain is not None else GpuPostChain()
    return chain.run(fused=fused, base=base, sigma=sigma, scale=scale,
                     sharpen_strength=sharpen_strength, out_dtype=out_dtype,
                     should_cancel=should_cancel)[1]


def invalidate(context=None):
    _CACHE.invalidate(context)
