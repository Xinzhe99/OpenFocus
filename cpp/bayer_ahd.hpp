#pragma once

#include <cstdint>

namespace openfocus {

// Colour layout of a 2x2 Bayer mosaic, indexed by (row & 1, col & 1) of the visible area.
struct BayerAhdLayout {
    int color[2][2];         // 0 red, 1 green, 2 blue
    uint16_t black[2][2];
    bool scaled = false;     // multiply by `scale` after the black level, as LibRaw's scale_colors does
    float scale[2][2] = {{1.0f, 1.0f}, {1.0f, 1.0f}};
};

// Adaptive homogeneity-directed (AHD) demosaic of a Bayer mosaic into camera-linear RGB.
//
// The output matches LibRaw 0.22's linear develop of the same mosaic sample for sample:
// raw colour, unit white balance, no scaling, no auto-brightness, gamma 1, 16-bit, AHD,
// clip highlights. With `layout.scaled` it matches the develop that LibRaw scales by the same
// factors first. `rgb_cam` is LibRaw's rgb_cam (3x3 used), which steers the CIELab
// homogeneity test. `cube_root` holds the 65536 CIE f(t) values LibRaw tabulates,
// f(i / 65535) with t^(1/3) from the C runtime's powf above 0.008856 and
// 7.787 t + 16/116 below; the caller computes it with the same powf LibRaw calls. `flip` is LibRaw's orientation code (bit 4 transposes, bit 2 flips
// rows, bit 1 flips columns); `out` is (H, W, 3), or (W, H, 3) when flip & 4.
//
// raw_stride is in elements. Each call runs on its own threads (num_threads <= 1 runs
// inline), so concurrent decodes do not queue behind the shared native pool.
// Returns true when the mosaic holds a zero sample: LibRaw repairs those before
// demosaicing for some cameras, so the caller must not use the result then.
bool bayer_ahd_linear_u16(const uint16_t* raw, int64_t raw_stride, int height, int width,
                          const BayerAhdLayout& layout, const float rgb_cam[3][3],
                          const float* cube_root, int flip, uint16_t* out, int num_threads);

// Smallest mosaic the kernel accepts in either dimension.
constexpr int kBayerAhdMinSize = 16;

}
