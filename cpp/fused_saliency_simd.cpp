// Fused guided-filter focus saliency engine (GFF Pass 1).
//
// The Python reference path materializes three full-frame float32 buffers per
// frame (channel sums, |Laplacian|, Gaussian blur) and then rescans the blur
// for the argmax update. This engine fuses the whole chain into one
// cache-resident pass per frame: each worker thread owns a small band scratch
// (a ring of horizontally filtered Laplacian rows plus a rolling three-row
// window of channel sums) and streams the raw pixels once, so an 8K stack
// never allocates a full-frame temporary.
//
// Semantics mirror fusion_methods/gff.py exactly:
//   * channel sums normalize through the same uint8 LUT / uint16 scale /
//     float32 divide as the Numba `_norm_px` kernel, with the same addition
//     order (`(v + v) + v` for gray, `(b + g) + r` for color, alpha ignored);
//   * the optional 2x reduction reproduces cv2.resize INTER_AREA area weights;
//   * |Laplacian(ksize=1)| accumulates in OpenCV's row-major float32 order
//     (bit-exact) with BORDER_REFLECT donor folding (loop, `-1 -> 0`,
//     `n -> n - 1`, matching cv2.borderInterpolate and the Numba `_reflect`);
//   * the separable Gaussian uses OpenCV's GaussianBlur kernel for ksize=0:
//     radius = floor(4 * sigma + 0.5) and getGaussianKernel weights (verified
//     bit-exact after the float32 cast); the downsampled path halves sigma;
//   * the argmax update uses strict `>` so the first frame keeps ties, and
//     frame_k == 0 initializes unconditionally.

#include "fused_saliency_simd.hpp"

#include <nanobind/ndarray.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <vector>

#include "thread_pool.hpp"

namespace nb = nanobind;

namespace openfocus {
namespace {

// Row-band height for the parallel saliency pass: small enough that the
// per-thread ring stays L2/L3-resident on 8K widths.
constexpr int64_t kBandH = 64;

// float32(255.0 / 65535.0), the shared u16 normalization scale.
constexpr float kScaleU16 = static_cast<float>(255.0 / 65535.0);

// Upper bound on the Gaussian radius derived from sigma (guards the int cast
// and keeps pathological sigma values out of the allocator).
constexpr double kMaxSigmaTimes4 = 1.0e5;

// OpenCV BORDER_REFLECT donor index: fold with `-p - 1` below zero and
// `n - 1 - (p - n)` above the last row, repeating until in range (n == 1
// collapses to 0). Matches cv2.borderInterpolate and the Numba `_reflect`.
inline int64_t reflect_idx(int64_t p, int64_t n) {
  if (n <= 1) {
    return 0;
  }
  while (p < 0 || p >= n) {
    if (p < 0) {
      p = -p - 1;
    }
    if (p >= n) {
      p = n - 1 - (p - n);
    }
  }
  return p;
}

// uint8 normalization LUT: float32(i) / float32(255.0), bit-exact with
// fusion_methods._cpu_common.U8_NORM_LUT.
const float* u8_norm_lut() {
  static const std::vector<float> lut = [] {
    std::vector<float> table(256);
    for (int i = 0; i < 256; ++i) {
      table[static_cast<size_t>(i)] = static_cast<float>(i) / 255.0f;
    }
    return table;
  }();
  return lut.data();
}

enum class RawKind { kU8, kU16, kF32 };

struct RawSource {
  RawKind kind = RawKind::kU8;
  int channels = 1;  // 1 = 2-D gray; 3 or 4 = interleaved color
  int64_t height = 0;
  int64_t width = 0;
  const void* data = nullptr;
};

// One full-resolution source row of normalized channel sums into `dst`.
// Addition order and normalization arithmetic reproduce the Numba
// `sum_to_f32_rows` / `_norm_px` kernels bit for bit.
void load_sum_row_u8(const RawSource& src, int64_t y, float* dst) {
  const float* lut = u8_norm_lut();
  const uint8_t* base =
      static_cast<const uint8_t*>(src.data) + y * src.width * src.channels;
  const int ch = src.channels;
  if (ch == 1) {
    for (int64_t x = 0; x < src.width; ++x) {
      const float v = lut[base[x]];
      dst[x] = (v + v) + v;
    }
    return;
  }
  for (int64_t x = 0; x < src.width; ++x) {
    const uint8_t* px = base + x * ch;
    const float b = lut[px[0]];
    const float g = lut[px[1]];
    const float r = lut[px[2]];
    dst[x] = (b + g) + r;
  }
}

void load_sum_row_u16(const RawSource& src, int64_t y, float* dst) {
  const uint16_t* base =
      static_cast<const uint16_t*>(src.data) + y * src.width * src.channels;
  const int ch = src.channels;
  if (ch == 1) {
    for (int64_t x = 0; x < src.width; ++x) {
      const float v = (static_cast<float>(base[x]) * kScaleU16) / 255.0f;
      dst[x] = (v + v) + v;
    }
    return;
  }
  for (int64_t x = 0; x < src.width; ++x) {
    const uint16_t* px = base + x * ch;
    const float b = (static_cast<float>(px[0]) * kScaleU16) / 255.0f;
    const float g = (static_cast<float>(px[1]) * kScaleU16) / 255.0f;
    const float r = (static_cast<float>(px[2]) * kScaleU16) / 255.0f;
    dst[x] = (b + g) + r;
  }
}

void load_sum_row_f32(const RawSource& src, int64_t y, float* dst) {
  const float* base =
      static_cast<const float*>(src.data) + y * src.width * src.channels;
  const int ch = src.channels;
  if (ch == 1) {
    for (int64_t x = 0; x < src.width; ++x) {
      const float v = base[x] / 255.0f;
      dst[x] = (v + v) + v;
    }
    return;
  }
  for (int64_t x = 0; x < src.width; ++x) {
    const float* px = base + x * ch;
    const float b = px[0] / 255.0f;
    const float g = px[1] / 255.0f;
    const float r = px[2] / 255.0f;
    dst[x] = (b + g) + r;
  }
}

void load_sum_row(const RawSource& src, int64_t y, float* dst) {
  switch (src.kind) {
    case RawKind::kU8:
      load_sum_row_u8(src, y, dst);
      break;
    case RawKind::kU16:
      load_sum_row_u16(src, y, dst);
      break;
    case RawKind::kF32:
      load_sum_row_f32(src, y, dst);
      break;
  }
}

// Area weights for one downsampled axis (cv2.resize INTER_AREA at ~2x):
// output i averages the source rows overlapping [i * scale, (i + 1) * scale).
struct AreaAxis {
  int64_t n_out = 0;
  int64_t kmax = 0;
  std::vector<int64_t> starts;
  std::vector<int64_t> counts;
  std::vector<float> weights;
};

AreaAxis make_area_axis(int64_t n_in, int64_t n_out) {
  AreaAxis ax;
  ax.n_out = n_out;
  const double scale = static_cast<double>(n_in) / static_cast<double>(n_out);
  ax.kmax = static_cast<int64_t>(std::ceil(scale)) + 1;
  const size_t out = static_cast<size_t>(n_out);
  ax.starts.assign(out, 0);
  ax.counts.assign(out, 0);
  ax.weights.assign(out * static_cast<size_t>(ax.kmax), 0.0f);
  for (int64_t i = 0; i < n_out; ++i) {
    const double lo = static_cast<double>(i) * scale;
    const double hi = static_cast<double>(i + 1) * scale;
    int64_t j = static_cast<int64_t>(std::floor(lo));
    if (j >= n_in) {
      j = n_in - 1;
    }
    ax.starts[static_cast<size_t>(i)] = j;
    int64_t cnt = 0;
    double total = 0.0;
    for (int64_t cand = j; cand < n_in && static_cast<double>(cand) < hi;
         ++cand) {
      const double ov = std::min(static_cast<double>(cand) + 1.0, hi) -
                        std::max(static_cast<double>(cand), lo);
      if (ov > 0.0) {
        total += ov;
        ++cnt;
      }
    }
    ax.counts[static_cast<size_t>(i)] = cnt;
    int64_t t = 0;
    for (int64_t cand = j; cand < n_in && static_cast<double>(cand) < hi;
         ++cand) {
      const double ov = std::min(static_cast<double>(cand) + 1.0, hi) -
                        std::max(static_cast<double>(cand), lo);
      if (ov > 0.0) {
        ax.weights[static_cast<size_t>(i) * ax.kmax + t] =
            static_cast<float>(ov / total);
        ++t;
      }
    }
  }
  return ax;
}

// OpenCV GaussianBlur derives the kernel for ksize=0 as
// ksize = 2 * round(4 * sigma) + 1 (verified against the installed OpenCV);
// make_gaussian_weights reproduces cv2.getGaussianKernel bit for bit after
// the float32 cast.
inline int gaussian_radius(double sigma) {
  return static_cast<int>(std::floor(sigma * 4.0 + 0.5));
}

std::vector<float> make_gaussian_weights(int radius, double sigma) {
  const int ksize = 2 * radius + 1;
  const size_t count = static_cast<size_t>(ksize);
  std::vector<double> g(count);
  const double s2 = 2.0 * sigma * sigma;
  double total = 0.0;
  for (int i = 0; i < ksize; ++i) {
    const double x = static_cast<double>(i - radius);
    g[static_cast<size_t>(i)] = std::exp(-(x * x) / s2);
    total += g[static_cast<size_t>(i)];
  }
  std::vector<float> w(count);
  for (int i = 0; i < ksize; ++i) {
    w[static_cast<size_t>(i)] =
        static_cast<float>(g[static_cast<size_t>(i)] / total);
  }
  return w;
}

struct SaliencyCtx {
  RawSource src;
  int64_t out_h = 0;
  int64_t out_w = 0;
  bool downsample = false;
  int radius = 0;
  std::vector<float> kernel;  // 2r + 1 symmetric weights
  AreaAxis axis_y;
  AreaAxis axis_x;
};

SaliencyCtx build_ctx(const RawSource& src, int64_t out_h, int64_t out_w,
                      float sigma, bool downsample_2x) {
  if (!(sigma > 0.0f) || !std::isfinite(sigma) ||
      static_cast<double>(sigma) * 4.0 > kMaxSigmaTimes4) {
    throw std::invalid_argument("sigma must be a positive finite value");
  }
  SaliencyCtx ctx;
  ctx.src = src;
  ctx.out_h = out_h;
  ctx.out_w = out_w;
  ctx.downsample = downsample_2x;
  // gff.py blurs the downsampled saliency with DEFAULT_SIGMA_R * 0.5.
  const double eff =
      downsample_2x ? static_cast<double>(sigma) * 0.5 : static_cast<double>(sigma);
  ctx.radius = gaussian_radius(eff);
  ctx.kernel = make_gaussian_weights(ctx.radius, eff);
  if (downsample_2x) {
    ctx.axis_y = make_area_axis(src.height, out_h);
    ctx.axis_x = make_area_axis(src.width, out_w);
  }
  return ctx;
}

// Per-thread band scratch. The ring holds one horizontally filtered Laplacian
// row per Gaussian tap of the band; the window is the rolling three-row set
// of channel sums feeding the Laplacian. Nothing here scales with the frame
// size beyond one row.
struct BandScratch {
  std::vector<float> ring;
  std::vector<float> window;
  std::vector<float> lap;
  std::vector<float> ext;
  std::vector<float> row_a;
  std::vector<float> row_b;
  std::vector<float> vrow;
};

void resize_scratch(BandScratch& sc, const SaliencyCtx& ctx, bool want_vrow) {
  const int64_t n = ctx.out_w;
  const int rad = ctx.radius;
  sc.ring.resize(static_cast<size_t>((kBandH + 2 * rad + 2) * n));
  sc.window.resize(static_cast<size_t>(3 * n));
  sc.lap.resize(static_cast<size_t>(n));
  sc.ext.resize(static_cast<size_t>(n + 2 * rad));
  if (ctx.downsample) {
    sc.row_a.resize(static_cast<size_t>(ctx.src.width));
    sc.row_b.resize(static_cast<size_t>(ctx.src.width));
  }
  if (want_vrow) {
    sc.vrow.resize(static_cast<size_t>(n));
  }
}

// Channel-sum row `hh` of the output grid into `dst`: a direct source row at
// full resolution, or an area-weighted reduction when downsampling.
void load_out_row(const SaliencyCtx& ctx, int64_t hh, float* dst,
                  BandScratch& sc) {
  if (!ctx.downsample) {
    load_sum_row(ctx.src, hh, dst);
    return;
  }
  const AreaAxis& ay = ctx.axis_y;
  const int64_t src_w = ctx.src.width;
  float* acc = sc.row_a.data();
  float* row = sc.row_b.data();
  std::fill_n(acc, static_cast<size_t>(src_w), 0.0f);
  const int64_t cnt = ay.counts[static_cast<size_t>(hh)];
  const int64_t start = ay.starts[static_cast<size_t>(hh)];
  const float* wy = ay.weights.data() + static_cast<size_t>(hh) * ay.kmax;
  for (int64_t t = 0; t < cnt; ++t) {
    load_sum_row(ctx.src, start + t, row);
    const float w = wy[static_cast<size_t>(t)];
    for (int64_t c = 0; c < src_w; ++c) {
      acc[c] += w * row[c];
    }
  }
  const AreaAxis& ax = ctx.axis_x;
  for (int64_t j = 0; j < ctx.out_w; ++j) {
    const size_t jx = static_cast<size_t>(j);
    const int64_t xs = ax.starts[jx];
    const float* wx = ax.weights.data() + jx * ax.kmax;
    const int64_t cx = ax.counts[jx];
    float v = 0.0f;
    for (int64_t u = 0; u < cx; ++u) {
      v += wx[static_cast<size_t>(u)] * acc[static_cast<size_t>(xs + u)];
    }
    dst[j] = v;
  }
}

// Steps A + B fused: for every Gaussian tap of the band, fetch the reflected
// channel-sum rows, form |Laplacian(ksize=1)| in OpenCV's bit-exact
// accumulation order, apply the symmetric horizontal Gaussian over a
// reflect-padded row, and store the result in ring slot `s`.
void fill_ring(const SaliencyCtx& ctx, int64_t y0, int64_t y1,
               BandScratch& sc) {
  const int64_t n = ctx.out_w;
  const int rad = ctx.radius;
  const int64_t taps = (y1 - y0) + 2 * rad;
  const int64_t t0 = y0 - rad;
  float* const ring = sc.ring.data();
  float* const lap = sc.lap.data();
  float* const ext = sc.ext.data();
  const float* wk = ctx.kernel.data() + rad;  // wk[d] = w[rad + d], symmetric

  float* pm = sc.window.data();
  float* p0 = pm + n;
  float* pp = p0 + n;
  int64_t wm = 0;
  int64_t w0 = 0;
  int64_t wp = 0;
  bool have_window = false;

  for (int64_t s = 0; s < taps; ++s) {
    const int64_t t = t0 + s;
    const int64_t j = reflect_idx(t, ctx.out_h);
    const int64_t tm = reflect_idx(j - 1, ctx.out_h);
    const int64_t tp = reflect_idx(j + 1, ctx.out_h);
    if (!have_window) {
      load_out_row(ctx, tm, pm, sc);
      wm = tm;
      load_out_row(ctx, j, p0, sc);
      w0 = j;
      load_out_row(ctx, tp, pp, sc);
      wp = tp;
      have_window = true;
    } else if (j == w0) {
      // Repeated center at a fold point: the window is already correct.
    } else if (j == w0 + 1) {
      // Slide up: rotate the window and load only the new row.
      float* tmp = pm;
      pm = p0;
      p0 = pp;
      pp = tmp;
      wm = w0;
      w0 = j;
      wp = reflect_idx(j + 1, ctx.out_h);
      load_out_row(ctx, wp, pp, sc);
    } else if (j == w0 - 1) {
      // Slide down: rotate the window and load only the new row.
      float* tmp = pp;
      pp = p0;
      p0 = pm;
      pm = tmp;
      wp = w0;
      w0 = j;
      wm = reflect_idx(j - 1, ctx.out_h);
      load_out_row(ctx, wm, pm, sc);
    } else {
      load_out_row(ctx, tm, pm, sc);
      wm = tm;
      load_out_row(ctx, j, p0, sc);
      w0 = j;
      load_out_row(ctx, tp, pp, sc);
      wp = tp;
    }

    // |Laplacian| row, OpenCV row-major accumulation order (bit-exact);
    // left/right donors at the image edge duplicate the edge sample.
    for (int64_t x = 0; x < n; ++x) {
      const float c = p0[x];
      const float lft = x > 0 ? p0[x - 1] : p0[0];
      const float rgt = x + 1 < n ? p0[x + 1] : p0[n - 1];
      float acc = pm[x];
      acc += lft;
      acc -= 4.0f * c;
      acc += rgt;
      acc += pp[x];
      lap[x] = std::fabsf(acc);
    }

    // Reflect-pad the Laplacian row, then the symmetric horizontal pass:
    // w[rad] * c + sum_d w[rad + d] * (lap[x + d] + lap[x - d]) halves the
    // multiplies via kernel symmetry.
    for (int p = 0; p < rad; ++p) {
      ext[static_cast<size_t>(p)] = lap[static_cast<size_t>(reflect_idx(p - rad, n))];
    }
    std::copy(lap, lap + n, ext + rad);
    for (int p = 0; p < rad; ++p) {
      ext[static_cast<size_t>(rad + n + p)] =
          lap[static_cast<size_t>(reflect_idx(n + p, n))];
    }
    float* const dst = ring + s * n;
    const float* const e_base = ext + rad;
    for (int64_t x = 0; x < n; ++x) {
      const float* const e = e_base + x;
      float acc = wk[0] * e[0];
      for (int d = 1; d <= rad; ++d) {
        acc += wk[d] * (e[d] + e[-d]);
      }
      dst[x] = acc;
    }
  }
}

// Step C (vertical half): blur one output row from the ring. Tap rows are
// already reflect-folded into ring slots, so the window is contiguous.
void vertical_row(const SaliencyCtx& ctx, int64_t y, int64_t y0, float* dst,
                  const BandScratch& sc) {
  const int64_t n = ctx.out_w;
  const int rad = ctx.radius;
  const float* mid = sc.ring.data() + (y - y0 + rad) * n;
  const float* wk = ctx.kernel.data() + rad;
  for (int64_t x = 0; x < n; ++x) {
    float acc = wk[0] * mid[x];
    for (int d = 1; d <= rad; ++d) {
      acc += wk[d] * (mid[x - d * n] + mid[x + d * n]);
    }
    dst[x] = acc;
  }
}

template <typename TIdx>
void argmax_band(const SaliencyCtx& ctx, int64_t y0, int64_t y1, float* best,
                 TIdx* idx, int frame_k, BandScratch& sc) {
  fill_ring(ctx, y0, y1, sc);
  const int64_t n = ctx.out_w;
  for (int64_t y = y0; y < y1; ++y) {
    vertical_row(ctx, y, y0, sc.vrow.data(), sc);
    float* brow = best + y * n;
    TIdx* irow = idx + y * n;
    if (frame_k == 0) {
      std::memcpy(brow, sc.vrow.data(), static_cast<size_t>(n) * sizeof(float));
      for (int64_t x = 0; x < n; ++x) {
        irow[x] = static_cast<TIdx>(frame_k);
      }
    } else {
      const float* v = sc.vrow.data();
      for (int64_t x = 0; x < n; ++x) {
        const float val = v[x];
        if (val > brow[x]) {
          brow[x] = val;
          irow[x] = static_cast<TIdx>(frame_k);
        }
      }
    }
  }
}

void map_band(const SaliencyCtx& ctx, int64_t y0, int64_t y1, float* out_sal,
              BandScratch& sc) {
  fill_ring(ctx, y0, y1, sc);
  const int64_t n = ctx.out_w;
  for (int64_t y = y0; y < y1; ++y) {
    vertical_row(ctx, y, y0, out_sal + y * n, sc);
  }
}

template <typename TIdx>
void run_argmax(const SaliencyCtx& ctx, float* best, TIdx* idx, int frame_k,
                int num_threads) {
  parallel_bands(
      ctx.out_h, kBandH, num_threads, [&](int64_t y0, int64_t y1) {
        thread_local BandScratch sc;
        resize_scratch(sc, ctx, true);
        argmax_band(ctx, y0, y1, best, idx, frame_k, sc);
      });
}

void run_map(const SaliencyCtx& ctx, float* out_sal, int num_threads) {
  parallel_bands(ctx.out_h, kBandH, num_threads,
                 [&](int64_t y0, int64_t y1) {
                   thread_local BandScratch sc;
                   resize_scratch(sc, ctx, false);
                   map_band(ctx, y0, y1, out_sal, sc);
                 });
}

// --------------------------------------------------------------------------
// nanobind bindings
// --------------------------------------------------------------------------

using ConstAnyCpuArray = nb::ndarray<nb::ro, nb::device::cpu>;
using AnyCpuArray = nb::ndarray<nb::device::cpu>;

RawSource extract_raw(const ConstAnyCpuArray& arr) {
  const int ndim = static_cast<int>(arr.ndim());
  if (ndim != 2 && ndim != 3) {
    throw std::invalid_argument("raw must be 2-D gray or 3-D 3/4-channel");
  }
  RawSource src;
  const auto dt = arr.dtype();
  if (dt == nb::dtype<uint8_t>()) {
    src.kind = RawKind::kU8;
  } else if (dt == nb::dtype<uint16_t>()) {
    src.kind = RawKind::kU16;
  } else if (dt == nb::dtype<float>()) {
    src.kind = RawKind::kF32;
  } else {
    throw std::invalid_argument("raw must be uint8, uint16, or float32");
  }
  const int64_t h = static_cast<int64_t>(arr.shape(0));
  const int64_t w = static_cast<int64_t>(arr.shape(1));
  if (h <= 0 || w <= 0) {
    throw std::invalid_argument("raw dimensions must be positive");
  }
  src.height = h;
  src.width = w;
  if (ndim == 2) {
    src.channels = 1;
    if ((w > 1 && static_cast<int64_t>(arr.stride(1)) != 1) ||
        (h > 1 && static_cast<int64_t>(arr.stride(0)) != w)) {
      throw std::invalid_argument("raw must be C-contiguous");
    }
  } else {
    const int64_t c = static_cast<int64_t>(arr.shape(2));
    if (c != 3 && c != 4) {
      throw std::invalid_argument("raw must have 3 or 4 channels");
    }
    src.channels = static_cast<int>(c);
    if (static_cast<int64_t>(arr.stride(2)) != 1 ||
        (w > 1 && static_cast<int64_t>(arr.stride(1)) != c) ||
        (h > 1 && static_cast<int64_t>(arr.stride(0)) != w * c)) {
      throw std::invalid_argument("raw must be C-contiguous");
    }
  }
  src.data = arr.data();
  return src;
}

float* extract_f32_2d(const AnyCpuArray& arr, int64_t h, int64_t w,
                      const char* what) {
  if (static_cast<int>(arr.ndim()) != 2 ||
      arr.dtype() != nb::dtype<float>() ||
      static_cast<int64_t>(arr.shape(0)) != h ||
      static_cast<int64_t>(arr.shape(1)) != w ||
      (w > 1 && static_cast<int64_t>(arr.stride(1)) != 1) ||
      (h > 1 && static_cast<int64_t>(arr.stride(0)) != w)) {
    throw std::invalid_argument(what);
  }
  return static_cast<float*>(arr.data());
}

void of_gff_fused_saliency_argmax_py(ConstAnyCpuArray raw, AnyCpuArray best_saliency,
                                     AnyCpuArray max_indices, int frame_k,
                                     float sigma, bool downsample_2x,
                                     int num_threads) {
  const RawSource src = extract_raw(raw);
  const int64_t out_h = downsample_2x ? src.height / 2 : src.height;
  const int64_t out_w = downsample_2x ? src.width / 2 : src.width;
  if (downsample_2x && (out_h <= 0 || out_w <= 0)) {
    throw std::invalid_argument("downsample_2x needs at least 2 raw rows and columns");
  }
  float* const best = extract_f32_2d(
      best_saliency, out_h, out_w,
      "best_saliency must be a C-contiguous float32 (out_h, out_w) array");
  if (static_cast<int>(max_indices.ndim()) != 2) {
    throw std::invalid_argument("max_indices must be a 2-D array");
  }
  const int64_t idx_h = static_cast<int64_t>(max_indices.shape(0));
  const int64_t idx_w = static_cast<int64_t>(max_indices.shape(1));
  const bool idx_u16 = max_indices.dtype() == nb::dtype<uint16_t>();
  const bool idx_ok = idx_u16 || max_indices.dtype() == nb::dtype<int32_t>();
  if (!idx_ok || idx_h != out_h || idx_w != out_w ||
      (out_w > 1 && static_cast<int64_t>(max_indices.stride(1)) != 1) ||
      (out_h > 1 && static_cast<int64_t>(max_indices.stride(0)) != out_w)) {
    throw std::invalid_argument(
        "max_indices must be a C-contiguous int32 or uint16 (out_h, out_w) array");
  }
  if (idx_u16 && (frame_k < 0 || frame_k > 65535)) {
    throw std::invalid_argument("frame_k must fit uint16 max_indices");
  }
  const SaliencyCtx ctx = build_ctx(src, out_h, out_w, sigma, downsample_2x);
  void* const idx_data = max_indices.data();
  {
    nb::gil_scoped_release release;
    if (idx_u16) {
      run_argmax(ctx, best, static_cast<uint16_t*>(idx_data), frame_k, num_threads);
    } else {
      run_argmax(ctx, best, static_cast<int32_t*>(idx_data), frame_k, num_threads);
    }
  }
}

void of_gff_fused_saliency_map_py(ConstAnyCpuArray raw, AnyCpuArray out_sal,
                                  float sigma, bool downsample_2x,
                                  int num_threads) {
  const RawSource src = extract_raw(raw);
  const int64_t out_h = downsample_2x ? src.height / 2 : src.height;
  const int64_t out_w = downsample_2x ? src.width / 2 : src.width;
  if (downsample_2x && (out_h <= 0 || out_w <= 0)) {
    throw std::invalid_argument("downsample_2x needs at least 2 raw rows and columns");
  }
  float* const sal = extract_f32_2d(
      out_sal, out_h, out_w,
      "out_sal must be a C-contiguous float32 (out_h, out_w) array");
  const SaliencyCtx ctx = build_ctx(src, out_h, out_w, sigma, downsample_2x);
  nb::gil_scoped_release release;
  run_map(ctx, sal, num_threads);
}

}  // namespace

void register_fused_saliency_kernels(nb::module_& m) {
  m.def("of_gff_fused_saliency_argmax", &of_gff_fused_saliency_argmax_py,
        nb::arg("raw"), nb::arg("best_saliency"), nb::arg("max_indices"),
        nb::arg("frame_k"), nb::arg("sigma") = 5.0f,
        nb::arg("downsample_2x") = false, nb::arg("num_threads") = 0,
        "Fused GFF saliency map plus argmax update for one raw frame.");
  m.def("of_gff_fused_saliency_map", &of_gff_fused_saliency_map_py,
        nb::arg("raw"), nb::arg("out_sal"), nb::arg("sigma") = 5.0f,
        nb::arg("downsample_2x") = false, nb::arg("num_threads") = 0,
        "Fused GFF saliency map for one raw frame.");
}

}  // namespace openfocus
