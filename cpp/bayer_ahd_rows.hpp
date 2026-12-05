#pragma once

#include <cstdint>

// Row kernels shared by the scalar and AVX2 builds of the Bayer AHD demosaic. Each AVX2
// kernel handles whole vectors from `x` onward and returns the first column it left for
// the scalar loop; the results are identical to the scalar kernels.

namespace openfocus {
namespace bayer_ahd_rows {

struct ColorRow {
    const uint16_t* above;   // mosaic rows y-1, y, y+1
    const uint16_t* centre;
    const uint16_t* below;
    const uint16_t* green_above;  // one direction's green, rows y-1, y, y+1
    const uint16_t* green_centre;
    const uint16_t* green_below;
    uint16_t* red;
    uint16_t* blue;
    int16_t* lab_l;
    int16_t* lab_a;
    int16_t* lab_b;
    int green_parity;   // column parity of the green sites in row y
    int row_color;      // colour (0 or 2) of the other sites in row y
    const float (*xyz_cam)[3];
    const float* cube_root;
};

struct HomogeneityRow {
    const int16_t* lab[2][3][3];  // [direction][channel][row y-1, y, y+1]
    uint8_t* homo[2];             // [direction], row y
};

struct CombineRow {
    const uint8_t* homo[2][3];    // [direction][row y-1, y, y+1]
    const uint16_t* red[2];       // [direction], row y
    const uint16_t* green[2];
    const uint16_t* blue[2];
    uint16_t* rgb;                // interleaved output row
};

int color_row_avx2(const ColorRow& row, int x, int x_end);
int homogeneity_row_avx2(const HomogeneityRow& row, int x, int x_end);
int combine_row_avx2(const CombineRow& row, int x, int x_end);

}  // namespace bayer_ahd_rows
}  // namespace openfocus
