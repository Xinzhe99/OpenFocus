#include "bayer_ahd.hpp"
#include "bayer_ahd_rows.hpp"
#include "simd_dispatch.hpp"

#include <algorithm>
#include <cstring>
#include <exception>
#include <mutex>
#include <thread>
#include <vector>

// Adaptive homogeneity-directed demosaicing (Hirakawa and Parks, "Adaptive
// homogeneity-directed demosaicing algorithm", IEEE Trans. Image Processing 14(3), 2005),
// in the integer and single-precision arithmetic LibRaw's linear develop uses, so the two
// agree sample for sample. Rows stream through small per-stage ring buffers:
//
//   mosaic row L  ->  green, per direction, row L-2  ->  red/blue and CIELab row L-3
//   ->  homogeneity row L-4  ->  output row L-5
//
// Each value depends only on the mosaic, so the result does not depend on band or tile
// boundaries. The stage ranges below are the ones LibRaw's tiles cover in total.
// This translation unit is built without floating-point contraction.

namespace openfocus {
namespace {

constexpr int kRing = 8;    // rows kept per stage, a power of two above the deepest lag (7)
constexpr int kBorder = 5;  // edge band filled from 3x3 neighbour averages
constexpr int kStage = 16;  // source rows gathered before a transposed write

// sRGB primaries to XYZ, and the D65 white point.
constexpr double kXyzFromRgb[3][3] = {
    {0.4124564, 0.3575761, 0.1804375},
    {0.2126729, 0.7151522, 0.0721750},
    {0.0193339, 0.1191920, 0.9503041}};
constexpr float kD65White[3] = {0.95047f, 1.0f, 1.08883f};

inline int clip16(int v) { return v < 0 ? 0 : (v > 65535 ? 65535 : v); }

inline int clamp_between(int v, int a, int b) {
    const int lo = a < b ? a : b;
    const int hi = a < b ? b : a;
    return v < lo ? lo : (v > hi ? hi : v);
}

struct Job {
    const uint16_t* raw;
    int64_t raw_stride;
    int height;
    int width;
    int color[2][2];
    uint16_t black[2][2];
    float xyz_cam[3][3];
    const float* cube_root;
    int flip;
    uint16_t* out;
    bool avx2;

    int color_at(int y, int x) const { return color[y & 1][x & 1]; }
};

// One band's ring buffers: kRing rows per stage, each `width` samples wide.
struct Rings {
    explicit Rings(int width)
        : w(width),
          mosaic(static_cast<size_t>(kRing) * width),
          staged(static_cast<size_t>(kStage) * width * 3) {
        for (int d = 0; d < 2; ++d) {
            green[d].assign(static_cast<size_t>(kRing) * width, 0);
            red[d].assign(static_cast<size_t>(kRing) * width, 0);
            blue[d].assign(static_cast<size_t>(kRing) * width, 0);
            for (int k = 0; k < 3; ++k) {
                lab[d][k].assign(static_cast<size_t>(kRing) * width, 0);
            }
            homo[d].assign(static_cast<size_t>(kRing) * width, 0);
        }
    }

    size_t slot(int y) const { return static_cast<size_t>(y & (kRing - 1)) * w; }

    int w;
    std::vector<uint16_t> mosaic;
    std::vector<uint16_t> green[2];  // direction 0 horizontal, 1 vertical
    std::vector<uint16_t> red[2];
    std::vector<uint16_t> blue[2];
    std::vector<int16_t> lab[2][3];
    std::vector<uint8_t> homo[2];
    std::vector<uint16_t> staged;    // up to kStage source rows awaiting orientation
};

// Returns whether the row holds a zero sample (LibRaw repairs those for some cameras).
bool load_mosaic_row(const Job& job, Rings& rings, int y) {
    const uint16_t* src = job.raw + static_cast<int64_t>(y) * job.raw_stride;
    uint16_t* dst = rings.mosaic.data() + rings.slot(y);
    const uint16_t b0 = job.black[y & 1][0];
    const uint16_t b1 = job.black[y & 1][1];
    uint16_t smallest = 0xffff;
    for (int x = 0; x < job.width; ++x) {
        const uint16_t v = src[x];
        const uint16_t b = (x & 1) ? b1 : b0;
        smallest = v < smallest ? v : smallest;
        dst[x] = v > b ? static_cast<uint16_t>(v - b) : 0;
    }
    return smallest == 0;
}

// Green in both directions for row y, columns [2, W-3]. Green sites keep their sample.
void green_row(const Job& job, Rings& rings, int y) {
    const uint16_t* m2 = rings.mosaic.data() + rings.slot(y - 2);
    const uint16_t* m1 = rings.mosaic.data() + rings.slot(y - 1);
    const uint16_t* m0 = rings.mosaic.data() + rings.slot(y);
    const uint16_t* p1 = rings.mosaic.data() + rings.slot(y + 1);
    const uint16_t* p2 = rings.mosaic.data() + rings.slot(y + 2);
    uint16_t* gh = rings.green[0].data() + rings.slot(y);
    uint16_t* gv = rings.green[1].data() + rings.slot(y);
    for (int x = 2; x <= job.width - 3; ++x) {
        if (job.color_at(y, x) == 1) {
            gh[x] = gv[x] = m0[x];
            continue;
        }
        const int h = ((m0[x - 1] + m0[x] + m0[x + 1]) * 2 - m0[x - 2] - m0[x + 2]) >> 2;
        gh[x] = static_cast<uint16_t>(clamp_between(h, m0[x - 1], m0[x + 1]));
        const int v = ((m1[x] + m0[x] + p1[x]) * 2 - m2[x] - p2[x]) >> 2;
        gv[x] = static_cast<uint16_t>(clamp_between(v, m1[x], p1[x]));
    }
}

inline void to_lab(const Job& job, int r, int g, int b, int16_t& lo, int16_t& ao, int16_t& bo) {
    const float rf = static_cast<float>(r);
    const float gf = static_cast<float>(g);
    const float bf = static_cast<float>(b);
    float xyz[3];
    for (int i = 0; i < 3; ++i) {
        float acc = 0.5f;
        acc += job.xyz_cam[i][0] * rf;
        acc += job.xyz_cam[i][1] * gf;
        acc += job.xyz_cam[i][2] * bf;
        xyz[i] = job.cube_root[clip16(static_cast<int>(acc))];
    }
    // Every value stays inside int16: L in [0, 6400], |a| < 27600, |b| < 11100.
    lo = static_cast<int16_t>(static_cast<int>(64.0f * (116.0f * xyz[1] - 16.0f)));
    ao = static_cast<int16_t>(static_cast<int>(32000.0f * (xyz[0] - xyz[1])));
    bo = static_cast<int16_t>(static_cast<int>(12800.0f * (xyz[1] - xyz[2])));
}

// Red, blue and CIELab in both directions for row y, columns [3, W-4].
void color_row(const Job& job, Rings& rings, int y) {
    const uint16_t* c0 = rings.mosaic.data() + rings.slot(y - 1);
    const uint16_t* c1 = rings.mosaic.data() + rings.slot(y);
    const uint16_t* c2 = rings.mosaic.data() + rings.slot(y + 1);
    const int green_parity = job.color_at(y, 0) == 1 ? 0 : 1;
    for (int d = 0; d < 2; ++d) {
        bayer_ahd_rows::ColorRow row{};
        row.above = c0;
        row.centre = c1;
        row.below = c2;
        row.green_above = rings.green[d].data() + rings.slot(y - 1);
        row.green_centre = rings.green[d].data() + rings.slot(y);
        row.green_below = rings.green[d].data() + rings.slot(y + 1);
        row.red = rings.red[d].data() + rings.slot(y);
        row.blue = rings.blue[d].data() + rings.slot(y);
        row.lab_l = rings.lab[d][0].data() + rings.slot(y);
        row.lab_a = rings.lab[d][1].data() + rings.slot(y);
        row.lab_b = rings.lab[d][2].data() + rings.slot(y);
        row.green_parity = green_parity;
        row.row_color = job.color_at(y, green_parity ^ 1);
        row.xyz_cam = job.xyz_cam;
        row.cube_root = job.cube_root;
        const uint16_t* g0 = row.green_above;
        const uint16_t* g1 = row.green_centre;
        const uint16_t* g2 = row.green_below;
        int x = 3;
        if (job.avx2) {
            x = bayer_ahd_rows::color_row_avx2(row, x, job.width - 3);
        }
        for (; x <= job.width - 4; ++x) {
            const int f = job.color_at(y, x);
            int rgb[3];
            rgb[1] = g1[x];
            if (f == 1) {
                const int across = job.color_at(y + 1, x);  // colour above and below
                const int along = 2 - across;               // colour left and right
                rgb[along] = clip16(c1[x] + ((c1[x - 1] + c1[x + 1] - g1[x - 1] - g1[x + 1]) >> 1));
                rgb[across] = clip16(c1[x] + ((c0[x] + c2[x] - g0[x] - g2[x]) >> 1));
            } else {
                const int other = 2 - f;  // the colour on the diagonals
                rgb[other] = clip16(
                    g1[x] + ((c0[x - 1] + c0[x + 1] + c2[x - 1] + c2[x + 1]
                              - g0[x - 1] - g0[x + 1] - g2[x - 1] - g2[x + 1] + 1) >> 2));
                rgb[f] = c1[x];
            }
            row.red[x] = static_cast<uint16_t>(rgb[0]);
            row.blue[x] = static_cast<uint16_t>(rgb[2]);
            to_lab(job, rgb[0], rgb[1], rgb[2], row.lab_l[x], row.lab_a[x], row.lab_b[x]);
        }
    }
}

// Homogeneity counts for row y, columns [4, W-5].
void homogeneity_row(const Job& job, Rings& rings, int y) {
    const size_t up = rings.slot(y - 1), mid = rings.slot(y), down = rings.slot(y + 1);
    uint8_t* hh = rings.homo[0].data() + mid;
    uint8_t* hv = rings.homo[1].data() + mid;
    int x = 4;
    if (job.avx2) {
        bayer_ahd_rows::HomogeneityRow row{};
        for (int d = 0; d < 2; ++d) {
            for (int k = 0; k < 3; ++k) {
                const int16_t* base = rings.lab[d][k].data();
                row.lab[d][k][0] = base + up;
                row.lab[d][k][1] = base + mid;
                row.lab[d][k][2] = base + down;
            }
        }
        row.homo[0] = hh;
        row.homo[1] = hv;
        x = bayer_ahd_rows::homogeneity_row_avx2(row, x, job.width - 4);
    }
    for (; x <= job.width - 5; ++x) {
        unsigned ldiff[2][4];
        unsigned abdiff[2][4];
        for (int d = 0; d < 2; ++d) {
            const int16_t* L = rings.lab[d][0].data();
            const int16_t* A = rings.lab[d][1].data();
            const int16_t* B = rings.lab[d][2].data();
            const size_t centre = mid + x;
            const size_t around[4] = {mid + x - 1, mid + x + 1, up + x, down + x};
            for (int i = 0; i < 4; ++i) {
                const size_t n = around[i];
                const int dl = L[centre] - L[n];
                const int da = A[centre] - A[n];
                const int db = B[centre] - B[n];
                ldiff[d][i] = static_cast<unsigned>(dl < 0 ? -dl : dl);
                // The sum of squares wraps modulo 2^32, as LibRaw's unsigned store does.
                abdiff[d][i] = static_cast<unsigned>(da) * static_cast<unsigned>(da)
                             + static_cast<unsigned>(db) * static_cast<unsigned>(db);
            }
        }
        const unsigned leps = std::min(std::max(ldiff[0][0], ldiff[0][1]),
                                       std::max(ldiff[1][2], ldiff[1][3]));
        const unsigned abeps = std::min(std::max(abdiff[0][0], abdiff[0][1]),
                                        std::max(abdiff[1][2], abdiff[1][3]));
        for (int d = 0; d < 2; ++d) {
            int count = 0;
            for (int i = 0; i < 4; ++i) {
                count += (ldiff[d][i] <= leps && abdiff[d][i] <= abeps) ? 1 : 0;
            }
            (d == 0 ? hh : hv)[x] = static_cast<uint8_t>(count);
        }
    }
}

// Edge pixel: its own sample, and each other colour as the integer mean of the samples
// of that colour in its 3x3 neighbourhood (left at zero when there are none).
void border_pixel(const Job& job, Rings& rings, int y, int x, uint16_t* rgb) {
    unsigned sum[3] = {0, 0, 0};
    unsigned count[3] = {0, 0, 0};
    for (int yy = y - 1; yy <= y + 1; ++yy) {
        if (yy < 0 || yy >= job.height) {
            continue;
        }
        const uint16_t* m = rings.mosaic.data() + rings.slot(yy);
        for (int xx = x - 1; xx <= x + 1; ++xx) {
            if (xx < 0 || xx >= job.width) {
                continue;
            }
            const int c = job.color_at(yy, xx);
            sum[c] += m[xx];
            ++count[c];
        }
    }
    const int f = job.color_at(y, x);
    const uint16_t* m0 = rings.mosaic.data() + rings.slot(y);
    for (int c = 0; c < 3; ++c) {
        if (c == f) {
            rgb[c] = m0[x];
        } else {
            rgb[c] = count[c] ? static_cast<uint16_t>(sum[c] / count[c]) : 0;
        }
    }
}

// Final RGB of source row y into `rgb` (W pixels).
void emit_row(const Job& job, Rings& rings, int y, uint16_t* rgb) {
    const int W = job.width;
    const int H = job.height;
    const bool edge_row = y < kBorder || y >= H - kBorder;
    const int inner_lo = edge_row ? W : kBorder;
    const int inner_hi = edge_row ? W : W - kBorder;  // exclusive
    for (int x = 0; x < std::min(inner_lo, W); ++x) {
        border_pixel(job, rings, y, x, rgb + 3 * x);
    }
    if (inner_lo < inner_hi) {
        const uint8_t* h[2][3];
        for (int d = 0; d < 2; ++d) {
            h[d][0] = rings.homo[d].data() + rings.slot(y - 1);
            h[d][1] = rings.homo[d].data() + rings.slot(y);
            h[d][2] = rings.homo[d].data() + rings.slot(y + 1);
        }
        const uint16_t* g[2] = {rings.green[0].data() + rings.slot(y),
                                rings.green[1].data() + rings.slot(y)};
        const uint16_t* r[2] = {rings.red[0].data() + rings.slot(y),
                                rings.red[1].data() + rings.slot(y)};
        const uint16_t* b[2] = {rings.blue[0].data() + rings.slot(y),
                                rings.blue[1].data() + rings.slot(y)};
        int x = inner_lo;
        if (job.avx2) {
            bayer_ahd_rows::CombineRow row{};
            for (int d = 0; d < 2; ++d) {
                for (int k = 0; k < 3; ++k) {
                    row.homo[d][k] = h[d][k];
                }
                row.red[d] = r[d];
                row.green[d] = g[d];
                row.blue[d] = b[d];
            }
            row.rgb = rgb;
            x = bayer_ahd_rows::combine_row_avx2(row, x, inner_hi);
        }
        for (; x < inner_hi; ++x) {
            int score[2];
            for (int d = 0; d < 2; ++d) {
                int s = 0;
                for (int k = 0; k < 3; ++k) {
                    s += h[d][k][x - 1] + h[d][k][x] + h[d][k][x + 1];
                }
                score[d] = s;
            }
            uint16_t* px = rgb + 3 * x;
            if (score[0] != score[1]) {
                const int d = score[1] > score[0] ? 1 : 0;
                px[0] = r[d][x];
                px[1] = g[d][x];
                px[2] = b[d][x];
            } else {
                px[0] = static_cast<uint16_t>((r[0][x] + r[1][x]) >> 1);
                px[1] = static_cast<uint16_t>((g[0][x] + g[1][x]) >> 1);
                px[2] = static_cast<uint16_t>((b[0][x] + b[1][x]) >> 1);
            }
        }
        for (int x = inner_hi; x < W; ++x) {
            border_pixel(job, rings, y, x, rgb + 3 * x);
        }
    }
}

// Writes staged source rows [y0, y0 + n) to the output in LibRaw's orientation: transpose
// (flip & 4), then mirror rows (flip & 2) and columns (flip & 1) of the source.
void write_oriented(const Job& job, const uint16_t* staged, int y0, int n) {
    const int W = job.width;
    const int H = job.height;
    const bool rows_reversed = (job.flip & 2) != 0;
    const bool cols_reversed = (job.flip & 1) != 0;
    if (!(job.flip & 4)) {
        for (int k = 0; k < n; ++k) {
            const int y = y0 + k;
            const uint16_t* src = staged + static_cast<size_t>(k) * W * 3;
            uint16_t* dst = job.out + static_cast<size_t>(rows_reversed ? H - 1 - y : y) * W * 3;
            if (!cols_reversed) {
                std::memcpy(dst, src, static_cast<size_t>(W) * 3 * sizeof(uint16_t));
                continue;
            }
            for (int x = 0; x < W; ++x) {
                const uint16_t* p = src + 3 * x;
                uint16_t* q = dst + 3 * (W - 1 - x);
                q[0] = p[0];
                q[1] = p[1];
                q[2] = p[2];
            }
        }
        return;
    }
    // Source column x becomes output row x (or W-1-x); the n staged rows land side by side.
    const int first = rows_reversed ? H - y0 - n : y0;
    for (int x = 0; x < W; ++x) {
        uint16_t* dst = job.out + (static_cast<size_t>(cols_reversed ? W - 1 - x : x) * H + first) * 3;
        for (int k = 0; k < n; ++k) {
            const uint16_t* p = staged + (static_cast<size_t>(rows_reversed ? n - 1 - k : k) * W + x) * 3;
            dst[3 * k] = p[0];
            dst[3 * k + 1] = p[1];
            dst[3 * k + 2] = p[2];
        }
    }
}

// Output rows [a, b). Earlier stages run over the halo the band reads.
// Output rows [a, b); earlier stages also run over the halo rows the band reads.
// Returns whether any mosaic row it loaded holds a zero sample.
bool run_band(const Job& job, int a, int b) {
    const int H = job.height;
    const size_t row_samples = static_cast<size_t>(job.width) * 3;
    Rings rings(job.width);
    bool saw_zero = false;
    for (int lead = a - 5; lead < b + 5; ++lead) {
        if (lead >= 0 && lead < H) {
            saw_zero |= load_mosaic_row(job, rings, lead);
        }
        const int g = lead - 2;
        if (g >= std::max(2, a - 3) && g < std::min(H - 2, b + 3)) {
            green_row(job, rings, g);
        }
        const int c = lead - 3;
        if (c >= std::max(3, a - 2) && c < std::min(H - 3, b + 2)) {
            color_row(job, rings, c);
        }
        const int h = lead - 4;
        if (h >= std::max(4, a - 1) && h < std::min(H - 4, b + 1)) {
            homogeneity_row(job, rings, h);
        }
        const int o = lead - 5;
        if (o < a || o >= b) {
            continue;
        }
        if (job.flip == 0) {
            emit_row(job, rings, o, job.out + static_cast<size_t>(o) * row_samples);
            continue;
        }
        const int k = (o - a) % kStage;
        emit_row(job, rings, o, rings.staged.data() + static_cast<size_t>(k) * row_samples);
        if (k == kStage - 1 || o == b - 1) {
            write_oriented(job, rings.staged.data(), o - k, k + 1);
        }
    }
    return saw_zero;
}

}  // namespace

bool bayer_ahd_linear_u16(const uint16_t* raw, int64_t raw_stride, int height, int width,
                          const BayerAhdLayout& layout, const float rgb_cam[3][3],
                          const float* cube_root, int flip, uint16_t* out, int num_threads) {
    Job job{};
    job.raw = raw;
    job.raw_stride = raw_stride;
    job.height = height;
    job.width = width;
    for (int i = 0; i < 2; ++i) {
        for (int j = 0; j < 2; ++j) {
            job.color[i][j] = layout.color[i][j];
            job.black[i][j] = layout.black[i][j];
        }
    }
    // Camera RGB to XYZ relative to D65, accumulated in single precision term by term.
    for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 3; ++j) {
            float acc = 0.0f;
            for (int k = 0; k < 3; ++k) {
                acc += static_cast<float>(kXyzFromRgb[i][k] * static_cast<double>(rgb_cam[k][j])
                                          / static_cast<double>(kD65White[i]));
            }
            job.xyz_cam[i][j] = acc;
        }
    }
    job.cube_root = cube_root;
    job.flip = flip & 7;
    job.out = out;
    job.avx2 = simd::use_avx2();

    const int threads = std::max(1, std::min(num_threads, std::max(1, height / 64)));
    if (threads == 1) {
        return run_band(job, 0, height);
    }
    std::vector<std::thread> helpers;
    std::vector<char> zero(static_cast<size_t>(threads), 0);
    std::exception_ptr error;
    std::mutex error_mutex;
    auto band = [&](int t) {
        const int a = static_cast<int>(static_cast<int64_t>(height) * t / threads);
        const int b = static_cast<int>(static_cast<int64_t>(height) * (t + 1) / threads);
        try {
            zero[static_cast<size_t>(t)] = run_band(job, a, b) ? 1 : 0;
        } catch (...) {
            std::lock_guard<std::mutex> lock(error_mutex);
            if (!error) {
                error = std::current_exception();
            }
        }
    };
    // Bands whose helper thread could not start run on this thread instead.
    int launched = 1;
    try {
        helpers.reserve(threads - 1);
        for (; launched < threads; ++launched) {
            helpers.emplace_back(band, launched);
        }
    } catch (...) {
        // Out of threads or memory for one: the loop below covers the rest.
    }
    band(0);
    for (int t = launched; t < threads; ++t) {
        band(t);
    }
    for (auto& th : helpers) {
        th.join();
    }
    if (error) {
        std::rethrow_exception(error);
    }
    return std::find(zero.begin(), zero.end(), 1) != zero.end();
}

}  // namespace openfocus
